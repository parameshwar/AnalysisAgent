# %%
import pandas as pd
import numpy as np
import utils
from dotenv import load_dotenv  
from langchain_core.messages import HumanMessage,SystemMessage
load_dotenv()  # Load environment variables from .env file

# %%
df = utils.load_and_preprocess_csv('flights.csv')

# %%
history=[]

# %%
def generate_chart_code(instruction:any):

    SYSTEM_PROMPT = """
                You are a data visualization expert. You will be given a pandas dataframe and a user query.
                The code should create a visualization from a dataframe 'df' that answers the user query.
                The code should be executable and return the result of the query.
                Return your answer *strictly* in the following format:
                <execute_python>
                # valid python code snippet here
                </execute_python> 
                Do not include any explanations or comments in your response, only provide the code snippet.
                """
     
    messages = [SystemMessage(content=SYSTEM_PROMPT), *history, HumanMessage(content=instruction)]
    response = utils.get_llm_response(messages)
    return response


# %%
initial_response = generate_chart_code("What is the number of passengers per year?")
initial_response

# %%
initial_response

# %%
import re
match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", initial_response)
if match:
    matched_code = match.group(1).strip()
    utils.run_generated_code(matched_code)

# %%
import matplotlib.pyplot as plt
from PIL import Image  # (kept if you need it elsewhere)

# %%
exec(matched_code)


