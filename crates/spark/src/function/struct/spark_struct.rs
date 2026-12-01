// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{ArrayRef, StructArray};
use arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion_common::{Result, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_macros::user_doc;

/// Spark-compatible `struct` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#struct>
///
/// This function only sees the data types of its arguments, so it
/// names every field `col1`, `col2`, ... SQL `struct(...)` is planned by
/// [`SparkFunctionPlanner`](crate::planner::SparkFunctionPlanner) to
/// `named_struct` instead, so that a column keeps its name.
#[user_doc(
    doc_section(label = "Struct Functions"),
    description = "Returns a struct with the given expressions as its fields. \
        A column argument keeps the name of the column, and so does an alias or a \
        field of a struct. Any other expression is named `col<N>`, where `N` is its \
        1-based position in the argument list, as in Spark. DataFusion's own `struct` \
        names fields `c0`, `c1`, ... instead. `struct()` returns an empty struct.",
    syntax_example = "struct(expr, ...)",
    sql_example = r#"```sql
> SELECT struct(1, 2, 3);
{col1: 1, col2: 2, col3: 3}
> SELECT struct(a, b + 1) FROM (VALUES (1, 2)) AS t(a, b);
{a: 1, col2: 3}
```"#,
    argument(
        name = "expr",
        description = "Zero or more expressions of any type, each becoming a field of the struct."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkStruct {
    signature: Signature,
}

impl Default for SparkStruct {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkStruct {
    pub fn new() -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkStruct {
    fn name(&self) -> &str {
        "struct"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("struct: return_type called instead of return_field_from_args")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        // Spark names the fields of a struct built from unnamed expressions
        // `col1`, `col2`, ... (1-based), whereas DataFusion uses `c0`, `c1`, ...
        let fields = args
            .arg_fields
            .iter()
            .enumerate()
            .map(|(pos, f)| {
                Field::new(format!("col{}", pos + 1), f.data_type().clone(), NULLABLE)
            })
            .collect::<Fields>();

        Ok(struct_field(self.name(), fields))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let DataType::Struct(fields) = args.return_type() else {
            return internal_err!("struct: incorrect return type");
        };
        build_struct(fields, &args.args, args.number_rows)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// Whether the fields of the result are nullable.
///
/// Spark makes a field nullable only if its argument is, but that would make
/// `array(struct(1, 'a'), struct(2, NULL))` fail here: the two structs would be
/// different types because of the nullability of their fields, and DataFusion's
/// `make_array` does not unify them (it panics with "Arrays with inconsistent
/// types passed to MutableArrayData"). DataFusion's own `struct` and
/// `named_struct` make every field nullable for this reason, so we do the same.
/// Revisit this when DataFusion unifies struct types that differ only in
/// nullability.
const NULLABLE: bool = true;

/// The result field. The struct itself is never NULL, because `build_struct`
/// does not create a null buffer.
fn struct_field(name: &str, fields: Fields) -> FieldRef {
    Arc::new(Field::new(name, DataType::Struct(fields), false))
}

fn build_struct(
    fields: &Fields,
    values: &[ColumnarValue],
    number_rows: usize,
) -> Result<ColumnarValue> {
    if fields.len() != values.len() {
        return internal_err!(
            "struct return type has {} fields but {} values were given",
            fields.len(),
            values.len()
        );
    }

    let arrays: Vec<ArrayRef> = ColumnarValue::values_to_arrays(values)?;
    // `try_new_with_length` also covers the struct without fields, which has no
    // child array to take the number of rows from.
    let array =
        StructArray::try_new_with_length(fields.clone(), arrays, None, number_rows)?;
    Ok(ColumnarValue::Array(Arc::new(array)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Int32Array, StringArray};
    use datafusion_common::ScalarValue;
    use datafusion_common::config::ConfigOptions;

    fn field(name: &str, data_type: DataType, nullable: bool) -> FieldRef {
        Arc::new(Field::new(name, data_type, nullable))
    }

    fn str_scalar(s: &str) -> ScalarValue {
        ScalarValue::Utf8(Some(s.to_string()))
    }

    fn struct_fields(field: &FieldRef) -> &Fields {
        let DataType::Struct(fields) = field.data_type() else {
            panic!("expected a struct, got {}", field.data_type());
        };
        fields
    }

    fn invoke(
        udf: &dyn ScalarUDFImpl,
        args: Vec<ColumnarValue>,
        arg_fields: Vec<FieldRef>,
        scalar_arguments: &[Option<&ScalarValue>],
        number_rows: usize,
    ) -> Result<StructArray> {
        let return_field = udf.return_field_from_args(ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments,
        })?;
        let ColumnarValue::Array(array) = udf.invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field,
            config_options: Arc::new(ConfigOptions::default()),
        })?
        else {
            panic!("expected an array result");
        };
        Ok(array
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("a struct array")
            .clone())
    }

    #[test]
    fn test_struct_fields_are_named_col_n() -> Result<()> {
        let return_field =
            SparkStruct::new().return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    field("a", DataType::Int32, true),
                    field("b", DataType::Utf8, true),
                    field("c", DataType::Boolean, true),
                ],
                scalar_arguments: &[None, None, None],
            })?;

        let expected = Fields::from(vec![
            Field::new("col1", DataType::Int32, true),
            Field::new("col2", DataType::Utf8, true),
            Field::new("col3", DataType::Boolean, true),
        ]);
        assert_eq!(struct_fields(&return_field), &expected);
        // The struct itself is never NULL.
        assert!(!return_field.is_nullable());
        Ok(())
    }

    #[test]
    fn test_struct_fields_are_nullable_even_for_non_nullable_arguments() -> Result<()> {
        // Otherwise structs that differ only in the nullability of a field would
        // be different types, and `array(struct(1, 'a'), struct(2, NULL))` panics.
        let return_field =
            SparkStruct::new().return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    field("a", DataType::Int32, false),
                    field("b", DataType::Int32, true),
                ],
                scalar_arguments: &[None, None],
            })?;

        assert!(struct_fields(&return_field).iter().all(|f| f.is_nullable()));
        Ok(())
    }

    #[test]
    fn test_struct_without_arguments_is_an_empty_struct() -> Result<()> {
        let array = invoke(&SparkStruct::new(), vec![], vec![], &[], 3)?;

        assert_eq!(array.len(), 3);
        assert_eq!(array.num_columns(), 0);
        assert_eq!(array.null_count(), 0);
        Ok(())
    }

    #[test]
    fn test_struct_invoke_with_arrays_and_scalars() -> Result<()> {
        let array = invoke(
            &SparkStruct::new(),
            vec![
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![
                    Some(1),
                    None,
                    Some(3),
                ]))),
                ColumnarValue::Scalar(str_scalar("x")),
            ],
            vec![
                field("a", DataType::Int32, true),
                field("b", DataType::Utf8, false),
            ],
            &[None, None],
            3,
        )?;

        assert_eq!(array.len(), 3);
        assert_eq!(array.null_count(), 0);
        assert_eq!(array.column_names(), vec!["col1", "col2"]);

        let col1 = array
            .column_by_name("col1")
            .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
            .expect("col1 is Int32");
        assert_eq!(col1, &Int32Array::from(vec![Some(1), None, Some(3)]));

        let col2 = array
            .column_by_name("col2")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .expect("col2 is Utf8");
        assert_eq!(col2, &StringArray::from(vec!["x", "x", "x"]));
        Ok(())
    }
}
