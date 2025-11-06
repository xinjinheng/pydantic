"""
Cross-language validation rule conversion and execution engine.
"""

import abc
import json
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass


@dataclass
class IRType:
    """
    Intermediate Representation (IR) for type definitions.
    """
    name: str
    base_type: str
    constraints: Optional[Dict[str, Any]] = None


@dataclass
class IRField:
    """
    Intermediate Representation (IR) for model fields.
    """
    name: str
    type: IRType
    required: bool
    default: Optional[Any] = None
    alias: Optional[str] = None
    validators: List[Dict[str, Any]] = None


@dataclass
class IRModel:
    """
    Intermediate Representation (IR) for entire models.
    """
    name: str
    fields: List[IRField]
    validators: List[Dict[str, Any]] = None  # Model-level validators
    config: Dict[str, Any] = None


class IRConverter(abc.ABC):
    """
    Abstract base class for IR converters.
    """
    
    @abc.abstractmethod
    def convert_model(self, model) -> IRModel:
        """
        Convert a Pydantic model to IR.
        """
        pass
    
    @abc.abstractmethod
    def convert_field(self, field) -> IRField:
        """
        Convert a Pydantic field to IR.
        """
        pass
    
    @abc.abstractmethod
    def convert_type(self, annotation) -> IRType:
        """
        Convert a Python type annotation to IR type.
        """
        pass


class DefaultIRConverter(IRConverter):
    """
    Default IR converter implementation for Pydantic models.
    """
    
    def convert_model(self, model) -> IRModel:
        """
        Convert a Pydantic model to IR.
        """
        fields = []
        for field_name, field in model.__pydantic_fields__.items():
            ir_field = self.convert_field(field)
            fields.append(ir_field)
        
        return IRModel(
            name=model.__name__,
            fields=fields,
            config=model.__pydantic_config__.__dict__ if hasattr(model, '__pydantic_config__') else {}
        )
    
    def convert_field(self, field) -> IRField:
        """
        Convert a Pydantic field to IR.
        """
        ir_type = self.convert_type(field.annotation)
        
        # Extract validators
        validators = []
        if hasattr(field, 'validators'):
            for validator in field.validators:
                validators.append({'name': validator.__name__})
        
        return IRField(
            name=field.name,
            type=ir_type,
            required=field.is_required(),
            default=field.default if field.default is not None else None,
            alias=field.alias,
            validators=validators
        )
    
    def convert_type(self, annotation) -> IRType:
        """
        Convert a Python type annotation to IR type.
        """
        type_str = str(annotation)
        base_type = type_str.split('[')[0] if '[' in type_str else type_str
        
        # Extract constraints
        constraints = None
        if '[' in type_str:
            # Handle generic types
            pass
        
        return IRType(
            name=type_str,
            base_type=base_type,
            constraints=constraints
        )


class CodeGenerator(abc.ABC):
    """
    Abstract base class for code generators.
    """
    
    @abc.abstractmethod
    def generate_code(self, ir_model: IRModel) -> str:
        """
        Generate code in the target language from IR.
        """
        pass


class JavaCodeGenerator(CodeGenerator):
    """
    Java code generator from IR.
    """
    
    def generate_code(self, ir_model: IRModel) -> str:
        """
        Generate Java code from IR.
        """
        code = []
        code.append(f"public class {ir_model.name} {{")
        
        # Generate fields
        for field in ir_model.fields:
            java_type = self._ir_type_to_java(field.type)
            code.append(f"    private {java_type} {field.name};")
        
        # Generate getters and setters
        for field in ir_model.fields:
            java_type = self._ir_type_to_java(field.type)
            # Getter
            code.append(f"    public {java_type} get{field.name.capitalize()}() {{")
            code.append(f"        return {field.name};")
            code.append(f"    }}")
            # Setter
            code.append(f"    public void set{field.name.capitalize()}({java_type} {field.name}) {{")
            code.append(f"        this.{field.name} = {field.name};")
            code.append(f"    }}")
        
        code.append(f"}}")
        
        return '\n'.join(code)
    
    def _ir_type_to_java(self, ir_type: IRType) -> str:
        """
        Convert IR type to Java type.
        """
        type_map = {
            'str': 'String',
            'int': 'int',
            'float': 'double',
            'bool': 'boolean',
            'list': 'List',
            'dict': 'Map',
            'Optional': 'Optional'
        }
        
        return type_map.get(ir_type.base_type, ir_type.base_type)


class GoCodeGenerator(CodeGenerator):
    """
    Go code generator from IR.
    """
    
    def generate_code(self, ir_model: IRModel) -> str:
        """
        Generate Go code from IR.
        """
        code = []
        code.append(f"package main")
        code.append(f"")
        code.append(f"type {ir_model.name} struct {{")
        
        for field in ir_model.fields:
            go_type = self._ir_type_to_go(field.type)
            json_tag = f`json:\"{field.alias or field.name}\"`
            code.append(f"    {field.name.capitalize()} {go_type} `{json_tag}`")
        
        code.append(f"}}")
        
        return '\n'.join(code)
    
    def _ir_type_to_go(self, ir_type: IRType) -> str:
        """
        Convert IR type to Go type.
        """
        type_map = {
            'str': 'string',
            'int': 'int',
            'float': 'float64',
            'bool': 'bool',
            'list': '[]interface{}',
            'dict': 'map[string]interface{}',
            'Optional': '*interface{}'
        }
        
        return type_map.get(ir_type.base_type, ir_type.base_type)


class RustCodeGenerator(CodeGenerator):
    """
    Rust code generator from IR.
    """
    
    def generate_code(self, ir_model: IRModel) -> str:
        """
        Generate Rust code from IR.
        """
        code = []
        code.append(f"#[derive(Debug, Serialize, Deserialize)]")
        code.append(f"struct {ir_model.name} {{")
        
        for field in ir_model.fields:
            rust_type = self._ir_type_to_rust(field.type)
            json_tag = f`json=\"{field.alias or field.name}\"`
            code.append(f"    {field.name}: {rust_type}, #[{json_tag}]")
        
        code.append(f"}}")
        
        return '\n'.join(code)
    
    def _ir_type_to_rust(self, ir_type: IRType) -> str:
        """
        Convert IR type to Rust type.
        """
        type_map = {
            'str': 'String',
            'int': 'i32',
            'float': 'f64',
            'bool': 'bool',
            'list': 'Vec<Box<dyn Any>>',
            'dict': 'HashMap<String, Box<dyn Any>>',
            'Optional': 'Option<Box<dyn Any>>'
        }
        
        return type_map.get(ir_type.base_type, ir_type.base_type)


class CrossLangEngine:
    """
    Main cross-language validation engine.
    """
    
    def __init__(self, converter: Optional[IRConverter] = None):
        self.converter = converter or DefaultIRConverter()
        self.generators: Dict[str, CodeGenerator] = {
            'java': JavaCodeGenerator(),
            'go': GoCodeGenerator(),
            'rust': RustCodeGenerator()
        }
    
    def convert_to_ir(self, model) -> IRModel:
        """
        Convert a Pydantic model to IR.
        """
        return self.converter.convert_model(model)
    
    def generate_code(self, ir_model: IRModel, language: str) -> str:
        """
        Generate code in the specified language from IR.
        """
        if language not in self.generators:
            raise ValueError(f"Unsupported language: {language}")
        
        return self.generators[language].generate_code(ir_model)
    
    def export_ir(self, ir_model: IRModel, format: str = 'json') -> str:
        """
        Export IR to JSON format.
        """
        if format != 'json':
            raise ValueError(f"Unsupported format: {format}")
        
        # Convert IR to dict
        ir_dict = {
            'name': ir_model.name,
            'fields': [],
            'config': ir_model.config or {}
        }
        
        for field in ir_model.fields:
            field_dict = {
                'name': field.name,
                'type': {
                    'name': field.type.name,
                    'base_type': field.type.base_type,
                    'constraints': field.type.constraints
                },
                'required': field.required,
                'default': field.default,
                'alias': field.alias,
                'validators': field.validators or []
            }
            ir_dict['fields'].append(field_dict)
        
        return json.dumps(ir_dict, indent=2)
    
    def import_ir(self, ir_data: str, format: str = 'json') -> IRModel:
        """
        Import IR from JSON format.
        """
        if format != 'json':
            raise ValueError(f"Unsupported format: {format}")
        
        ir_dict = json.loads(ir_data)
        
        fields = []
        for field_dict in ir_dict['fields']:
            ir_type = IRType(
                name=field_dict['type']['name'],
                base_type=field_dict['type']['base_type'],
                constraints=field_dict['type']['constraints']
            )
            
            ir_field = IRField(
                name=field_dict['name'],
                type=ir_type,
                required=field_dict['required'],
                default=field_dict['default'],
                alias=field_dict['alias'],
                validators=field_dict['validators']
            )
            fields.append(ir_field)
        
        return IRModel(
            name=ir_dict['name'],
            fields=fields,
            config=ir_dict['config']
        )


# Example usage
if __name__ == "__main__":
    from pydantic import BaseModel, Field
    
    class User(BaseModel):
        name: str
        age: int = Field(..., ge=18)
        email: str
        active: bool = True
    
    engine = CrossLangEngine()
    ir_model = engine.convert_to_ir(User)
    
    print("IR Model:")
    print(engine.export_ir(ir_model))
    
    print("\nJava Code:")
    print(engine.generate_code(ir_model, 'java'))
    
    print("\nGo Code:")
    print(engine.generate_code(ir_model, 'go'))
    
    print("\nRust Code:")
    print(engine.generate_code(ir_model, 'rust'))
