"""
State machine based complex business process validation system.
"""

import abc
import json
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass


@dataclass
class State:
    """
    Represents a state in the state machine.
    """
    name: str
    description: str
    validation_rules: Optional[List[Dict[str, Any]]] = None  # Dynamic rules for this state
    entry_actions: Optional[List[Callable]] = None  # Actions to execute on entry
    exit_actions: Optional[List[Callable]] = None  # Actions to execute on exit


@dataclass
class Transition:
    """
    Represents a transition between states.
    """
    from_state: str
    to_state: str
    condition: Optional[Union[str, Callable]] = None  # Condition for transition
    event: Optional[str] = None  # Event that triggers transition
    priority: int = 5


@dataclass
class StateMachineConfig:
    """
    Configuration for a state machine.
    """
    initial_state: str
    states: List[State]
    transitions: List[Transition]
    enable_persistence: bool = False
    lock_type: str = 'optimistic'  # 'optimistic' or 'pessimistic'


class StateMachine(abc.ABC):
    """
    Abstract base class for state machines.
    """
    
    def __init__(self, config: StateMachineConfig):
        self.config = config
        self.current_state = config.initial_state
        self.state_map: Dict[str, State] = {state.name: state for state in config.states}
        self.transition_map: Dict[str, List[Transition]] = {}
        
        # Build transition map
        for transition in config.transitions:
            if transition.from_state not in self.transition_map:
                self.transition_map[transition.from_state] = []
            self.transition_map[transition.from_state].append(transition)
        
        # Sort transitions by priority
        for state in self.transition_map:
            self.transition_map[state].sort(key=lambda x: x.priority, reverse=True)
    
    @abc.abstractmethod
    def validate_transition(self, from_state: str, to_state: str, data: Dict[str, Any]) -> bool:
        """
        Validate if a transition is allowed.
        """
        pass
    
    @abc.abstractmethod
    def execute_transition(self, event: str, data: Dict[str, Any]) -> Tuple[bool, str, List[str]]:
        """
        Execute a transition based on an event.
        """
        pass
    
    @abc.abstractmethod
    def get_valid_transitions(self, data: Dict[str, Any]) -> List[str]:
        """
        Get all valid transitions from current state.
        """
        pass
    
    def get_state(self, state_name: str) -> Optional[State]:
        """
        Get a state by name.
        """
        return self.state_map.get(state_name)


class DefaultStateMachine(StateMachine):
    """
    Default state machine implementation.
    """
    
    def validate_transition(self, from_state: str, to_state: str, data: Dict[str, Any]) -> bool:
        """
        Validate if a transition is allowed.
        """
        if from_state not in self.transition_map:
            return False
        
        # Find transition
        for transition in self.transition_map[from_state]:
            if transition.to_state == to_state:
                # Check condition
                if not transition.condition:
                    return True
                
                # Evaluate condition
                if callable(transition.condition):
                    return transition.condition(data)
                elif isinstance(transition.condition, str):
                    # Simple expression evaluation (use with caution)
                    try:
                        return eval(transition.condition, {}, data)
                    except:
                        return False
        
        return False
    
    def execute_transition(self, event: str, data: Dict[str, Any]) -> Tuple[bool, str, List[str]]:
        """
        Execute a transition based on an event.
        """
        errors = []
        
        # Find applicable transitions
        if self.current_state not in self.transition_map:
            return False, self.current_state, ["No transitions from current state"]
        
        applicable_transitions = []
        for transition in self.transition_map[self.current_state]:
            if transition.event == event:
                # Check condition
                if not transition.condition or self.validate_transition(self.current_state, transition.to_state, data):
                    applicable_transitions.append(transition)
        
        if not applicable_transitions:
            return False, self.current_state, [f"No valid transition for event {event}"]
        
        # Get highest priority transition
        transition = applicable_transitions[0]
        
        # Execute exit actions
        current_state_obj = self.get_state(self.current_state)
        if current_state_obj and current_state_obj.exit_actions:
            for action in current_state_obj.exit_actions:
                action(data)
        
        # Execute validation rules for target state
        target_state_obj = self.get_state(transition.to_state)
        if target_state_obj and target_state_obj.validation_rules:
            # For simplicity, we'll just check if rules exist
            # In real implementation, we'd evaluate these rules
            pass
        
        # Update state
        old_state = self.current_state
        self.current_state = transition.to_state
        
        # Execute entry actions
        if target_state_obj and target_state_obj.entry_actions:
            for action in target_state_obj.entry_actions:
                action(data)
        
        return True, self.current_state, []
    
    def get_valid_transitions(self, data: Dict[str, Any]) -> List[str]:
        """
        Get all valid transitions from current state.
        """
        valid = []
        
        if self.current_state not in self.transition_map:
            return valid
        
        for transition in self.transition_map[self.current_state]:
            if self.validate_transition(self.current_state, transition.to_state, data):
                valid.append(transition.to_state)
        
        return valid
    
    def generate_dot(self) -> str:
        """
        Generate DOT format for visualization.
        """
        dot = ["digraph StateMachine {"]
        dot.append(f"    rankdir=LR;")
        dot.append(f"    node [shape=oval];")
        
        # Add states
        for state_name, state in self.state_map.items():
            dot.append(f"    {state_name} [label=\"{state_name}: {state.description}\"];")
        
        # Add transitions
        for from_state, transitions in self.transition_map.items():
            for transition in transitions:
                event_label = f" [{transition.event}]" if transition.event else ""
                dot.append(f"    {from_state} -> {transition.to_state} [label=\"{event_label}\"];")
        
        dot.append(f"}")
        return '\n'.join(dot)


class StateMachineMixin:
    """
    Mixin class to add state machine capabilities to BaseModel.
    """
    
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        
        # Check if state machine is defined
        if hasattr(cls, '__pydantic_state_machine__'):
            cls._state_machine = cls.__pydantic_state_machine__
        else:
            cls._state_machine = None
    
    def validate_state_transition(self, event: str, data: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, List[str]]:
        """
        Validate and execute a state transition.
        """
        if not self._state_machine:
            return False, "", ["No state machine defined"]
        
        if data is None:
            data = self.model_dump()
        
        return self._state_machine.execute_transition(event, data)
    
    def get_current_state(self) -> str:
        """
        Get current state.
        """
        if not self._state_machine:
            return ""
        return self._state_machine.current_state
    
    def get_valid_transitions(self) -> List[str]:
        """
        Get valid transitions from current state.
        """
        if not self._state_machine:
            return []
        return self._state_machine.get_valid_transitions(self.model_dump())
    
    def generate_state_machine_dot(self) -> str:
        """
        Generate DOT format for state machine visualization.
        """
        if not self._state_machine:
            return ""
        return self._state_machine.generate_dot()


# Example usage
if __name__ == "__main__":
    # Define states
    states = [
        State(name="draft", description="Draft state"),
        State(name="review", description="Review state"),
        State(name="approved", description="Approved state"),
        State(name="rejected", description="Rejected state")
    ]
    
    # Define transitions
    transitions = [
        Transition(from_state="draft", to_state="review", event="submit"),
        Transition(from_state="review", to_state="approved", event="approve", condition="data['approval_count'] >= 2"),
        Transition(from_state="review", to_state="rejected", event="reject"),
        Transition(from_state="rejected", to_state="draft", event="revise"),
        Transition(from_state="approved", to_state="draft", event="revise")
    ]
    
    # Create state machine
    config = StateMachineConfig(
        initial_state="draft",
        states=states,
        transitions=transitions
    )
    
    sm = DefaultStateMachine(config)
    
    # Test transitions
    data = {"approval_count": 0}
    print(f"Current state: {sm.current_state}")
    print(f"Valid transitions: {sm.get_valid_transitions(data)}")
    
    success, new_state, errors = sm.execute_transition("submit", data)
    print(f"Transition submit: {success}, New state: {new_state}, Errors: {errors}")
    
    data["approval_count"] = 2
    success, new_state, errors = sm.execute_transition("approve", data)
    print(f"Transition approve: {success}, New state: {new_state}, Errors: {errors}")
    
    # Generate DOT
    print("\nState Machine DOT:")
    print(sm.generate_dot())
