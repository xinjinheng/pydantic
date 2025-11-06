"""Dynamic rule engine for Pydantic validation."""

from __future__ import annotations as _annotations

import json
import yaml
from typing import Any, Dict, List, Optional, Union
from pydantic_core import PydanticCustomError


class Rule:
    """A single validation rule."""
    
    def __init__(
        self,
        name: str,
        condition: str,
        error_message: str,
        priority: int = 0,
        version: str = "1.0",
        enabled: bool = True
    ):
        self.name = name
        self.condition = condition
        self.error_message = error_message
        self.priority = priority
        self.version = version
        self.enabled = enabled
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert rule to dictionary."""
        return {
            "name": self.name,
            "condition": self.condition,
            "error_message": self.error_message,
            "priority": self.priority,
            "version": self.version,
            "enabled": self.enabled
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Rule:
        """Create rule from dictionary."""
        return cls(**data)
    
    def evaluate(self, data: Dict[str, Any]) -> bool:
        """Evaluate the rule condition against the data."""
        # Simple implementation using eval for demonstration
        # In production, we should use a safer expression evaluator
        try:
            return bool(eval(self.condition, {}, data))
        except Exception as e:
            raise PydanticCustomError(
                "rule_evaluation_error",
                f"Error evaluating rule '{self.name}': {str(e)}"
            )


class RuleSet:
    """A set of validation rules with version control and priority."""
    
    def __init__(self, rules: List[Rule] = None):
        self.rules = rules or []
        self._sort_rules()
    
    def _sort_rules(self) -> None:
        """Sort rules by priority (descending)."""
        self.rules.sort(key=lambda r: r.priority, reverse=True)
    
    def add_rule(self, rule: Rule) -> None:
        """Add a rule to the set."""
        self.rules.append(rule)
        self._sort_rules()
    
    def remove_rule(self, rule_name: str) -> None:
        """Remove a rule by name."""
        self.rules = [r for r in self.rules if r.name != rule_name]
    
    def get_rules_by_version(self, version: str) -> List[Rule]:
        """Get all rules for a specific version."""
        return [r for r in self.rules if r.version == version and r.enabled]
    
    def evaluate(self, data: Dict[str, Any], version: Optional[str] = None) -> List[str]:
        """Evaluate all enabled rules against the data."""
        errors = []
        rules_to_evaluate = self.rules if version is None else self.get_rules_by_version(version)
        
        for rule in rules_to_evaluate:
            if rule.enabled and rule.evaluate(data):
                errors.append(rule.error_message)
        
        return errors
    
    def to_json(self, indent: int = 2) -> str:
        """Convert rule set to JSON."""
        return json.dumps([r.to_dict() for r in self.rules], indent=indent)
    
    @classmethod
    def from_json(cls, json_str: str) -> RuleSet:
        """Create rule set from JSON."""
        data = json.loads(json_str)
        return cls([Rule.from_dict(item) for item in data])
    
    def to_yaml(self) -> str:
        """Convert rule set to YAML."""
        return yaml.dump([r.to_dict() for r in self.rules])
    
    @classmethod
    def from_yaml(cls, yaml_str: str) -> RuleSet:
        """Create rule set from YAML."""
        data = yaml.safe_load(yaml_str)
        return cls([Rule.from_dict(item) for item in data])


def validate_with_rules(data: Dict[str, Any], ruleset: RuleSet, version: Optional[str] = None) -> None:
    """Validate data against a rule set."""
    errors = ruleset.evaluate(data, version)
    if errors:
        raise PydanticCustomError(
            "rule_validation_failed",
            "Validation failed with rules: {errors}",
            {"errors": errors}
        )
