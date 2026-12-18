@echo off
:: LiteLLM Gateway - Service Wrapper
:: Adds user site-packages to PYTHONPATH so all modules are found
set PYTHONPATH=C:\Users\chenl\AppData\Roaming\Python\Python311\site-packages;C:\Users\chenl\.conda\envs\litellm\Lib\site-packages
cd /d "D:\0.litellm\llm_gateway"
C:\Users\chenl\.conda\envs\litellm\python.exe start.py
