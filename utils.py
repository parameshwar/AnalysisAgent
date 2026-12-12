from langchain.chat_models import  init_chat_model
import traceback
import re
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import pandas as pd

load_dotenv()

def load_and_preprocess_csv(file_path) -> pd.DataFrame:
    """
    Loads a CSV file into a pandas DataFrame and performs basic preprocessing.
    """
    # Load the CSV file
    df = pd.read_csv(file_path)
    
    # Basic preprocessing (e.g., handling missing values)
    df.fillna(0, inplace=True)  # Example: Fill missing values with 0
    
    return df

def get_llm():
    """
    Initializes and returns a generic chat instance with specified parameters.

    Returns:
        Chat: An instance of the chat class configured with 
                    temperature, model name, and API key.
    """
    return init_chat_model("anthropic:claude-haiku-5-5")

def get_llm_response(messages):
    """
    Sends a list of messages to the language model and returns the response.
    
    Args:
        messages (list): A list of messages to send to the language model.
        """
    llm = get_llm()
    response = llm.invoke(messages)
    return response.content[-1]["text"]

def extract_code(code: any) -> str:
 
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code)
    return match.group(1).strip() if match else None


def run_generated_code(code: any, max_retries: int = 1) -> any:
    # Implementation for running generated code
    for attempt in range(max_retries):
        try:
            exec(code)
            return code
        except Exception as e:
            tb = traceback.format_exc()
            if attempt == max_retries:
                return code
            fix_prompt = f"""
The following code snippet raised an exception when executed.
fix the code so that it can be executed without errors.

Rules:
- Produces the same chart
- should return only the corrected code in the format <execute_python> python code here </execute_python>
- use matplotlib/pandas for plotting

Error:
{tb}

Code:
{code}
"""
            messages = [HumanMessage(content=fix_prompt)]
            code = get_llm_response(messages) 

