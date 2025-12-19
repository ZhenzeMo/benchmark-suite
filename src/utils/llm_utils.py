"""
LLM Client Utilities
Universal interface for calling different LLM models with function calling support.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class LLMClient:
    """Universal LLM client supporting multiple models and function calling"""
    
    # Model configurations
    MODEL_CONFIGS = {
        'qwen': {
            'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key_env': 'QWEN_API_KEY',
            'tool_choice_format': 'object',
        },
        'deepseek': {
            'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'api_key_env': 'QWEN_API_KEY',
            'tool_choice_format': 'object',
        },
        'llama': {
            'base_url': 'https://api.novita.ai/openai',
            'api_key_env': 'LLAMA_API_KEY',
            'tool_choice_format': 'string',
        },
        'gpt': {
            'base_url': 'https://api.openai.com/v1',
            'api_key_env': 'OPENAI_API_KEY',
            'tool_choice_format': 'object',
        },
    }
    
    def __init__(self, model_name: str, temperature: float = 0.1, seed: int = 42, 
                 debug: bool = False, max_retries: int = 10, timeout: float = 120.0):
        """
        Initialize LLM client
        
        Args:
            model_name: Model identifier
                - Qwen: 'qwen-flash', 'qwen-plus', 'qwen-max'
                - DeepSeek: 'deepseek-chat', 'deepseek-reasoner' (via aliyun)
                - Llama: 'meta-llama/llama-3.3-70b-instruct'
                - GPT: 'gpt-4o', 'gpt-4-turbo', etc.
            temperature: Sampling temperature
            seed: Random seed for reproducibility
            debug: Enable debug output
            max_retries: Maximum retry attempts
            timeout: Request timeout in seconds
        """
        self.model_name = model_name
        self.temperature = temperature
        self.seed = seed
        self.debug = debug
        
        # Detect model type and get configuration
        self.model_type = self._detect_model_type()
        config = self.MODEL_CONFIGS[self.model_type]
        
        # Get API key
        api_key = os.getenv(config['api_key_env'])
        if not api_key:
            raise ValueError(f"API key not found: {config['api_key_env']}")
        
        # Initialize OpenAI client
        self.client = OpenAI(
            base_url=config['base_url'],
            api_key=api_key,
            max_retries=max_retries,
            timeout=timeout
        )
        
        self.tool_choice_format = config['tool_choice_format']
        
        if debug:
            masked_key = f"{api_key[:8]}...{api_key[-8:]}" if len(api_key) > 16 else f"{api_key[:4]}...{api_key[-4:]}"
            logger.info(f"LLMClient initialized: {model_name} ({self.model_type})")
            logger.info(f"API Key ({config['api_key_env']}): {masked_key}")
    
    def _detect_model_type(self) -> str:
        """Detect model type from model name"""
        model_lower = self.model_name.lower()
        
        if 'llama' in model_lower:
            return 'llama'
        elif 'deepseek' in model_lower:
            return 'deepseek'
        elif model_lower.startswith('gpt') or model_lower.startswith('o1'):
            return 'gpt'
        elif 'qwen' in model_lower:
            return 'qwen'
        else:
            # Default to qwen for aliyun models
            return 'qwen'
    
    def call(self, messages: List[Dict[str, str]], tools: Optional[List[Dict]] = None,
             tool_choice: Optional[Any] = None, max_tokens: Optional[int] = None,
             **kwargs) -> Dict[str, Any]:
        """
        Make LLM API call
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: Optional list of function calling tools
            tool_choice: Optional tool choice specification
            max_tokens: Optional max tokens limit
            **kwargs: Additional API parameters
        
        Returns:
            Dict with 'content' (text response) or 'tool_calls' (function calls)
        """
        # Build API parameters
        api_params = {
            'model': self.model_name,
            'messages': messages,
            'temperature': self.temperature,
            'seed': self.seed,
            **kwargs
        }
        
        # Add max_tokens if specified
        if max_tokens:
            api_params['max_tokens'] = max_tokens
        
        # Add tools and tool_choice if provided
        if tools:
            api_params['tools'] = tools
            if tool_choice:
                api_params['tool_choice'] = tool_choice
            elif self.tool_choice_format == 'string':
                api_params['tool_choice'] = 'required'
            elif self.tool_choice_format == 'object' and len(tools) == 1:
                # Auto-specify function for single tool
                func_name = tools[0]['function']['name']
                api_params['tool_choice'] = {
                    'type': 'function',
                    'function': {'name': func_name}
                }
        
        if self.debug:
            logger.info(f"LLM Call: {self.model_name}")
            logger.info(f"Messages: {json.dumps(messages, ensure_ascii=False)[:500]}...")
            if tools:
                logger.info(f"Tools: {[t['function']['name'] for t in tools]}")
        
        # Make API call
        response = self.client.chat.completions.create(**api_params)
        
        # Parse response
        message = response.choices[0].message
        
        result = {}
        if hasattr(message, 'tool_calls') and message.tool_calls:
            # Function calling response
            tool_call = message.tool_calls[0]
            result['tool_calls'] = [{
                'function_name': tool_call.function.name,
                'arguments': json.loads(tool_call.function.arguments)
            }]
            if self.debug:
                logger.info(f"Function call: {tool_call.function.name}")
                logger.info(f"Arguments: {result['tool_calls'][0]['arguments']}")
        else:
            # Text response
            result['content'] = message.content if message.content else ""
            if self.debug:
                logger.info(f"Response: {result['content'][:200]}...")
        
        return result
    
    def call_with_function(self, messages: List[Dict[str, str]], 
                          function_name: str, function_schema: Dict,
                          **kwargs) -> Dict[str, Any]:
        """
        Simplified function calling - returns parsed function arguments directly
        
        Args:
            messages: List of message dicts
            function_name: Name of the function
            function_schema: Function parameters schema
            **kwargs: Additional API parameters
        
        Returns:
            Dict with parsed function arguments, or empty dict on error
        """
        tools = [{
            'type': 'function',
            'function': {
                'name': function_name,
                'description': function_schema.get('description', ''),
                'parameters': function_schema.get('parameters', {})
            }
        }]
        
        try:
            result = self.call(messages, tools=tools, **kwargs)
            
            if 'tool_calls' in result:
                return result['tool_calls'][0]['arguments']
            else:
                logger.warning(f"No tool calls in response, got text: {result.get('content', '')[:100]}")
                return {}
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse function arguments: {e}")
            return {}
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return {}


def create_client(model_name: str, **kwargs) -> LLMClient:
    """
    Convenience function to create LLM client
    
    Supported models:
    - Qwen: qwen-flash, qwen-plus, qwen-max (aliyun)
    - DeepSeek: deepseek-chat, deepseek-reasoner (aliyun)
    - Llama: meta-llama/llama-3.3-70b-instruct (novita)
    - GPT: gpt-4o, gpt-4-turbo, etc. (openai)
    """
    return LLMClient(model_name, **kwargs)

