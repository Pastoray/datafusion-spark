// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_common::{Result, ScalarValue};
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::planner::{ExprPlanner, PlannerResult};
use datafusion_expr::{Expr, lit};
#[cfg(feature = "sql")]
use datafusion_expr::{
    ExprSchemable, planner::RawBinaryExpr, sqlparser::ast::BinaryOperator,
};

/// An [`ExprPlanner`] that plans SQL syntax using Apache Spark semantics.
///
/// Currently this maps:
///
/// * `EXTRACT(field FROM expr)` to the Spark `date_part` function
/// * `SUBSTRING(expr FROM start FOR len)` to the Spark `substring` function
/// * `struct(expr, ...)` to a struct that is named as in Spark: a column (or an
///   alias, or a field of a struct) keeps its name, and any other expression
///   is named `col<N>` after its 1-based position
///
/// It is registered automatically by
/// `SessionStateBuilderSpark::with_spark_features` (requires the `core`
/// feature), or you can register it yourself with
/// `SessionContext::register_expr_planner`.
#[derive(Default, Debug)]
pub struct SparkFunctionPlanner;

impl ExprPlanner for SparkFunctionPlanner {
    #[cfg(feature = "sql")]
    fn plan_binary_op(
        &self,
        expr: RawBinaryExpr,
        schema: &datafusion_common::DFSchema,
    ) -> Result<PlannerResult<RawBinaryExpr>> {
        if expr.op != BinaryOperator::Divide {
            return Ok(PlannerResult::Original(expr));
        }

        let left_type = expr.left.get_type(schema)?;
        let right_type = expr.right.get_type(schema)?;

        // Spark keeps DECIMAL arithmetic for DECIMAL / DECIMAL and for DECIMAL
        // divided by an integral type, and coerces both operands to DOUBLE as
        // soon as a floating point type is involved:
        //
        //   CAST(1 AS DECIMAL(10,2)) / 2                 -> DECIMAL
        //   CAST(1 AS DECIMAL(10,2)) / 2.0               -> DECIMAL
        //   CAST(1 AS DECIMAL(10,2)) / CAST(2 AS DOUBLE) -> DOUBLE
        //
        // DataFusion's `/` derives the same precision and scale for the DECIMAL
        // cases, but it does not agree with Spark everywhere (for example on a
        // DECIMAL division by zero in non-ANSI mode, where Spark returns NULL);
        // those differences are tracked separately.
        //
        // Operands that do not look numeric here also keep the `/` operator. That
        // includes a `NULL` literal and string operands (`1 / NULL`, `'4' / 2`),
        // which Spark casts to DOUBLE; handling those needs a wider coercion
        // change than this planner can make.
        let keeps_decimal_division = (left_type.is_decimal() && right_type.is_decimal())
            || (left_type.is_decimal() && right_type.is_integer())
            || (left_type.is_integer() && right_type.is_decimal());

        if !left_type.is_numeric() || !right_type.is_numeric() || keeps_decimal_division {
            return Ok(PlannerResult::Original(expr));
        }

        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(
                crate::function::math::spark_divide(),
                vec![expr.left, expr.right],
            ),
        )))
    }

    fn plan_extract(&self, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(crate::function::datetime::date_part(), args),
        )))
    }

    fn plan_substring(&self, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(crate::function::string::substring(), args),
        )))
    }

    fn plan_struct_literal(
        &self,
        args: Vec<Expr>,
        is_named_struct: bool,
    ) -> Result<PlannerResult<Vec<Expr>>> {
        // A named struct comes as `[name, value, name, value, ...]`, where DataFusion
        // names an entry without a name `c<i>` (`i` counts from 0). An unnamed
        // struct comes as `[value, value, ...]`.
        let entries = if is_named_struct {
            match split_named_entries(&args) {
                Some(entries) => entries,
                None => return Ok(PlannerResult::Original(args)),
            }
        } else {
            args.into_iter().map(|value| (None, value)).collect()
        };

        // `struct()` is an empty struct, which `named_struct` does not accept.
        if entries.is_empty() {
            return Ok(PlannerResult::Planned(Expr::ScalarFunction(
                ScalarFunction::new_udf(crate::function::r#struct::r#struct(), vec![]),
            )));
        }

        let args = entries
            .into_iter()
            .enumerate()
            .flat_map(|(pos, (name, value))| {
                let name = name.unwrap_or_else(|| spark_field_name(&value, pos));
                [lit(name), value]
            })
            .collect();

        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(datafusion_functions::core::named_struct(), args),
        )))
    }
}

/// Pairs up the `[name, value, ...]` arguments of a named struct. A name that
/// DataFusion made up for an entry without one is returned as `None`.
///
/// Returns `None` if the arguments are not in that form.
///
/// DataFusion's made-up name `c<i>` cannot be told apart from a user's explicit
/// `value AS c<i>` at the same position, so that rare alias is renamed too.
fn split_named_entries(args: &[Expr]) -> Option<Vec<(Option<String>, Expr)>> {
    let (pairs, rest) = args.as_chunks::<2>();
    if !rest.is_empty() {
        return None;
    }
    pairs
        .iter()
        .enumerate()
        .map(|(pos, [name, value])| {
            let Expr::Literal(ScalarValue::Utf8(Some(name)), _) = name else {
                return None;
            };
            let made_up = *name == format!("c{pos}");
            Some(((!made_up).then(|| name.clone()), value.clone()))
        })
        .collect()
}

/// The name Spark gives the field of `value`, which is at `pos` (counting from
/// 0) in the arguments of `struct`: see `CreateStruct.apply` in Spark.
fn spark_field_name(value: &Expr, pos: usize) -> String {
    let name = match value {
        // Spark uses the last part of a qualified column `a.b.c`.
        Expr::Column(column) => Some(column.name.clone()),
        Expr::Alias(alias) => Some(alias.name.clone()),
        // `struct(s.x)` keeps the name of the field `x` it reads.
        Expr::ScalarFunction(f) if f.func.name() == "get_field" => match f.args.get(1) {
            Some(Expr::Literal(ScalarValue::Utf8(Some(name)), _)) => Some(name.clone()),
            _ => None,
        },
        _ => None,
    };
    name.filter(|name| !name.is_empty())
        .unwrap_or_else(|| format!("col{}", pos + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_expr::col;

    #[test]
    fn test_spark_field_name() {
        // A column, an alias and a struct field keep their name.
        assert_eq!(spark_field_name(&col("a"), 0), "a");
        assert_eq!(spark_field_name(&col("t.a"), 3), "a");
        assert_eq!(spark_field_name(&col("a").alias("x"), 1), "x");
        let field =
            datafusion_functions::core::get_field().call(vec![col("s"), lit("f")]);
        assert_eq!(spark_field_name(&field, 2), "f");

        // Anything else is named after its 1-based position.
        assert_eq!(spark_field_name(&lit(1), 0), "col1");
        assert_eq!(spark_field_name(&(col("a") + lit(1)), 1), "col2");
    }

    #[test]
    fn test_split_named_entries_finds_the_names_datafusion_made_up() {
        // `struct(1 AS a, 2, 3 AS c1)`: DataFusion names the second entry `c1`.
        let args = vec![lit("a"), lit(1), lit("c1"), lit(2), lit("x"), lit(3)];
        let entries = split_named_entries(&args).unwrap();
        let names = entries
            .iter()
            .map(|(n, _)| n.as_deref())
            .collect::<Vec<_>>();
        assert_eq!(names, vec![Some("a"), None, Some("x")]);

        // Not `[name, value, ...]`.
        assert!(split_named_entries(&[lit("a")]).is_none());
        assert!(split_named_entries(&[lit(1), lit(2)]).is_none());
    }

    #[test]
    fn test_plan_struct_literal() -> Result<()> {
        let planner = SparkFunctionPlanner;

        let PlannerResult::Planned(Expr::ScalarFunction(f)) =
            planner.plan_struct_literal(vec![col("a"), lit(1)], false)?
        else {
            panic!("expected a planned function");
        };
        assert_eq!(f.func.name(), "named_struct");
        assert_eq!(f.args, vec![lit("a"), col("a"), lit("col2"), lit(1)]);

        // No arguments is an empty struct, which `named_struct` does not accept.
        let PlannerResult::Planned(Expr::ScalarFunction(f)) =
            planner.plan_struct_literal(vec![], false)?
        else {
            panic!("expected a planned function");
        };
        assert_eq!(f.func.name(), "struct");
        assert!(f.args.is_empty());
        Ok(())
    }
}
