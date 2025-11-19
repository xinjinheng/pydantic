use std::borrow::Cow;
use std::sync::Arc;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::definitions::DefinitionsBuilder;
use crate::serializers::SerializationState;
use crate::tools::SchemaDict;

use super::{infer_json_key_known, BuildSerializer, CombinedSerializer, IsType, ObType, TypeSerializer};

#[derive(Debug)]
pub struct NullableSerializer {
    serializer: Arc<CombinedSerializer>,
}

impl BuildSerializer for NullableSerializer {
    const EXPECTED_TYPE: &'static str = "nullable";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedSerializer>>,
    ) -> PyResult<Arc<CombinedSerializer>> {
        let sub_schema = schema.get_as_req(intern!(schema.py(), "schema"))?;
        Ok(CombinedSerializer::Nullable(Self {
            serializer: CombinedSerializer::build(&sub_schema, config, definitions)?,
        })
        .into())
    }
}

impl_py_gc_traverse!(NullableSerializer { serializer });

impl TypeSerializer for NullableSerializer {
    fn to_python<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        state: &mut SerializationState<'_, 'py>,
    ) -> PyResult<Py<PyAny>> {
        let py = value.py();
        match state.extra.ob_type_lookup.is_type(value, ObType::None) {
            IsType::Exact => {
                match state.extra.config.null_mode {
                    NullMode::Null => Ok(py.None()),
                    NullMode::Skip => {
                        // For Python output, we can't really skip fields, so we still return None
                        Ok(py.None())
                    },
                    NullMode::Default => {
                        // For default mode, we should use the field's default value
                        // or the config-specified default value if available
                        if let Some(default_value) = state.field_default {
                            Ok(default_value.into_py(py))
                        } else {
                            Ok(py.None())
                        }
                    },
                }
            },
            // I don't think subclasses of None can exist
            _ => self.serializer.to_python(value, state),
        }
    }

    fn json_key<'a, 'py>(
        &self,
        key: &'a Bound<'py, PyAny>,
        state: &mut SerializationState<'_, 'py>,
    ) -> PyResult<Cow<'a, str>> {
        match state.extra.ob_type_lookup.is_type(key, ObType::None) {
            IsType::Exact => infer_json_key_known(ObType::None, key, state),
            _ => self.serializer.json_key(key, state),
        }
    }

    fn serde_serialize<'py, S: serde::ser::Serializer>(
        &self,
        value: &Bound<'py, PyAny>,
        serializer: S,
        state: &mut SerializationState<'_, 'py>,
    ) -> Result<S::Ok, S::Error> {
        match state.extra.ob_type_lookup.is_type(value, ObType::None) {
            IsType::Exact => {
                match state.extra.config.null_mode {
                    NullMode::Null => serializer.serialize_none(),
                    NullMode::Skip => {
                        // In serde, we can skip fields by returning () for structured types
                        // For other types, we still need to serialize something
                        if serializer.is_human_readable() {
                            serializer.serialize_none()
                        } else {
                            // For non-human-readable formats, we might need a different approach
                            serializer.serialize_none()
                        }
                    },
                    NullMode::Default => {
                        // For default mode, we should serialize the field's default value
                        // This requires accessing the field's default value from the model
                        // For now, we'll still serialize None until full support is implemented
                        serializer.serialize_none()
                    },
                }
            },
            _ => self.serializer.serde_serialize(value, serializer, state),
        }
    }

    fn get_name(&self) -> &str {
        Self::EXPECTED_TYPE
    }

    fn retry_with_lax_check(&self) -> bool {
        self.serializer.retry_with_lax_check()
    }
}
