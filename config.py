import os


meta_agent_config = {
    "environment": {
        "cwd": "/testbed",
        "timeout": 1200,
        "pull_timeout": 1200,
        "env": {
            "PAGER": "cat",
            "MANPAGER": "cat",
            "LESS": "-R",
            "PIP_PROGRESS_BAR": "off",
            "TQDM_DISABLE": "1",
        },
        "container_timeout": "4h",
    },
    # "model": {
    #     "model_name": "dashscope/qwen3-coder-480b-a35b-instruct",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 262144,
    #         "max_input_tokens": 204800,
    #         "max_output_tokens": 65536,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "dashscope/qwen3-coder-next",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 262144,
    #         "max_input_tokens": 204800,
    #         "max_output_tokens": 65536,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    "model": {
        "model_name": "dashscope/qwen3-coder-plus",
        "litellm_model_registry": os.path.join(
            os.path.dirname(__file__),
            "configs",
            "litellm_model_registry.json",
        ),
        "model_kwargs": {
            "api_base": "",  # Configure your API base URL here
            "custom_model_max_tokens": 1000000,
            "max_input_tokens": 997952,
            "max_output_tokens": 65536,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "repetition_penalty": 1.05,
        },
    },
    # "model": {
    #     "model_name": "dashscope/qwen3.5-flash",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 983616,
    #         "max_input_tokens": 983616,
    #         "max_output_tokens": 65536,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "dashscope/qwen3.5-plus",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 1000000,
    #         "max_input_tokens": 983616,
    #         "max_output_tokens": 65536,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "dashscope/glm-5",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 202752,
    #         "max_input_tokens": 202752,
    #         "max_output_tokens": 16384,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "dashscope/MiniMax-M2.5",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 196608,
    #         "max_input_tokens": 196601,
    #         "max_output_tokens": 32768,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "dashscope/deepseek-v3.2",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "",  # Configure your API base URL here
    #         "custom_model_max_tokens": 131072,
    #         "max_input_tokens": 98304,
    #         "max_output_tokens": 65536,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "openrouter/google/gemini-3.1-flash-lite-preview",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "https://openrouter.ai/api/v1",
    #         "drop_params": True,
    #         "custom_model_max_tokens": 1048576,
    #         "max_input_tokens": 1048576,
    #         "max_output_tokens": 65536,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },
    # "model": {
    #     "model_name": "openrouter/stepfun/step-3.5-flash:free",
    #     "litellm_model_registry": os.path.join(
    #         os.path.dirname(__file__),
    #         "configs",
    #         "litellm_model_registry.json",
    #     ),
    #     "model_kwargs": {
    #         "api_base": "https://openrouter.ai/api/v1",
    #         "drop_params": True,
    #         "custom_model_max_tokens": 256000,
    #         "max_input_tokens": 256000,
    #         "max_output_tokens": 256000,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "top_k": 20,
    #         # "repetition_penalty": 1.05,
    #     },
    # },

    # "model": {
    #     "model_name": "openrouter/openai/gpt-5-mini",
    #     # "litellm_model_registry": ...,
    #     "model_kwargs": {
    #         "api_base": "https://openrouter.ai/api/v1",
    #         "drop_params": True,
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "max_tokens": 8192,
    #     },
    # },

    # "model": {
    #     "model_name": "openrouter/anthropic/claude-haiku-4.5",
    #     # "litellm_model_registry": ...,
    #     "model_kwargs": {
    #         "api_base": "https://openrouter.ai/api/v1",
    #         "drop_params": True,
    #         "extra_body": {
    #             "reasoning": {
    #                 "max_tokens": 8000
    #             }
    #         }
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "max_tokens": 8192,
    #     },
    # },


    # "model": {
    #     "model_name": "openrouter/google/gemini-3-flash-preview",
    #     # "litellm_model_registry": ...,
    #     "model_kwargs": {
    #         "api_base": "https://openrouter.ai/api/v1",
    #         "drop_params": True,
    #         "extra_body": {
    #             "reasoning": {
    #                 "max_tokens": 8000
    #             }
    #         }
    #         # "temperature": 0.7,
    #         # "top_p": 0.8,
    #         # "max_tokens": 8192,
    #     },
    # },

    "agent": {
        "mode": "standard",
        "step_limit": 100000,
        "cost_limit": 3.0,
        "enable_periodic_backoff_check": True,
        "enable_terminating_exception_backoff_check": True,
        "use_reasoning_standard_prompts": False,
    },
    "model_lb": {
        "keys": []  # Add your API keys here
    },
}
