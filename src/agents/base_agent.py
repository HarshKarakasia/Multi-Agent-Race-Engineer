from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import Any

class BaseAgent(ABC):
    """
    Abstract base class for all multi-agent system components.
    Ensures that every agent has a standard interface.
    """
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        
    @abstractmethod
    def run(self, **kwargs) -> BaseModel:
        """
        Execute the agent's logic.
        Must return a Pydantic model representing structured output.
        """
        pass
        
    @abstractmethod
    def _build_prompt(self, **kwargs) -> str:
        """
        Constructs the specific prompt for this agent.
        """
        pass
