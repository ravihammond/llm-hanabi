import os
import backoff
from openai import OpenAI, OpenAIError
from pprint import pprint
from dotenv import load_dotenv, find_dotenv

# Load environment variables from a .env file
load_dotenv(find_dotenv())

# Color helper class.
class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

class LLMModelWrapper:
    def __init__(
        self,
        system_message,
        model="deepseek/deepseek-r1",
        max_retries=100,
        top_p=0.95,
        frequency_penalty=0,
        presence_penalty=0,
        temperature=0.6,
        max_tokens=1000,
        **kwargs
    ):
        self._model = model
        self._max_retries = max_retries
        self._messages = [{"role": "system", "content": system_message}]
        self._model_params = {
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        }
        self._client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv('OPENROUTER_API_KEY')
        )

    @backoff.on_exception(
        backoff.expo, OpenAIError, base=1, max_time=300, max_value=60)
    def _chat_completion(self):
        return self._client.chat.completions.create(
            model=self._model,
            messages=self._messages,
            **self._model_params
        )

    def step(self, user_input, verbose=0, agent_name=""):
        if verbose >= 2:
            print(f"\n{bcolors.OKBLUE}<{agent_name} Prompt>{bcolors.ENDC}")
            print(user_input)
        self._messages.append({"role": "user", "content": user_input})

        attempt = 0
        while attempt < self._max_retries:
            try:
                completion = self._chat_completion()
                assistant_reply = completion.choices[0].message.content.strip()
                if len(assistant_reply) >= 5:
                    self._messages.append({"role": "assistant", "content": assistant_reply})
                    if verbose >= 1:
                        print(f"\n{bcolors.OKBLUE}<{agent_name} Response>{bcolors.ENDC}")
                        print(f"{bcolors.OKGREEN}{assistant_reply}{bcolors.ENDC}")
                    return assistant_reply
                else:
                    attempt += 1
            except OpenAIError as e:
                print(f"Error: {e}")
                raise

        print("Max retries reached. No valid response obtained.")
        return None

