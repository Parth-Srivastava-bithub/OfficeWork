import os
from typing import Optional, Dict, List, Any
import requests
from openai import OpenAI
from dotenv import load_dotenv
from rich import print
load_dotenv()
from langchain_groq import ChatGroq
import time
import json
from pydantic import BaseModel, Field

# --- Helper function ---
def usage_to_dict(usage_obj):
    """
    Safely converts an OpenAI-style Usage object into a dictionary.

    This helper function is used to ensure that the token usage
    information can be easily serialized (e.g., to JSON) and
    handled, even if the API returns None or an unexpected format.

    Args:
        usage_obj: The 'usage' object from an OpenAI API completion.

    Returns:
        dict: A dictionary containing 'prompt_tokens',
              'completion_tokens', and 'total_tokens'. Returns an
              empty dict or a string representation on error.
    """
    if usage_obj:
        try:
            return {
                "prompt_tokens": usage_obj.prompt_tokens,
                "completion_tokens": usage_obj.completion_tokens,
                "total_tokens": usage_obj.total_tokens
            }
        except AttributeError:
            return str(usage_obj) # Fallback
    return {}


class ChatWithOpenRouter:
    def __init__(self, personal_persona: str = None, bot_persona:str = None, list_of_providers: List[Any] = None, set_provider: str = None):
        """
        Initializes the ChatWithOpenRouter client.

        This method sets up the connection to the OpenRouter API using
        the provided API key and referral headers. It also initializes
        class-level variables for storing personas, provider lists,
        chat history (memory), and performance reports.

        Args:
            personal_persona (str, optional): A string describing the user's
                persona to guide the model's responses. Defaults to None.
            bot_persona (str, optional): A string describing the bot's
                persona for it to adopt. Defaults to None.
            list_of_providers (List[Any], optional): A list of OpenRouter
                provider slugs (e.g., 'deepinfra/fp4') to be used in
                batch testing methods. Defaults to None.
            set_provider (str, optional): The default provider slug to use
                for single-chat methods like `just_chat`. Defaults to None.
        """
        self.client = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            default_headers={"HTTP-Referer": "http://localhost:5000"}  # required by OpenRouter
        )
        self.report_list: List[Any] = []
        self.list_of_providers = list_of_providers

        self.user_persona = personal_persona
        self.bot_persona = bot_persona
        self.time_taken_by_each_provider = []

        self.memory_context = []
        self.current_provider = set_provider

    def chat_with_provider(self, message: str, provider: Optional[str] = None, to_guide_bot: str = "") -> dict:
        """
        Sends a single chat message to a specific OpenRouter provider.

        This is the core method for communicating with the API. It constructs
        the full prompt (including personas and guidance), sends the request
        to the specified provider, and then fetches metadata about that
        provider (like latency and uptime) from the OpenRouter /providers
        endpoint.

        Args:
            message (str): The user's input message.
            provider (Optional[str], optional): The specific provider slug
                (e.g., 'z-ai') to use for this request. If None,
                OpenRouter uses its default. Defaults to None.
            to_guide_bot (str, optional): Additional, specific instructions
                for the bot for this single turn. Defaults to "".

        Returns:
            dict: A dictionary containing:
                - 'chat_response' (str): The bot's reply.
                - 'token_usage' (object): The raw Usage object from the API.
                - 'provider_info' (dict): Metadata about the provider.
        """
        extra_body = {}
        if provider:
            extra_body = {
                "provider": {
                    "order": [provider]
                }
            }

        final_message = f"""
        User Persona: {self.user_persona},
        Your Persona: {self.bot_persona},
        User Message: {message}
        You have to reply like this following Your persona {to_guide_bot}
        """
        
        try:
            completion = self.client.chat.completions.create(
                model='z-ai/glm-4.6',
                messages=[{"role": "user", "content": final_message}],
                extra_body=extra_body
            )
            chat_response = completion.choices[0].message.content
            usage = completion.usage
        except Exception as e:
            print(f"[bold red]API Error for provider {provider}: {e}[/bold red]")
            return {
                "chat_response": f"Error: Could not get response from {provider}. {e}",
                "token_usage": None, # Use None, will be handled by usage_to_dict
                "provider_info": {"error": str(e)}
            }

        # Fetch metadata
        providers_url = "https://openrouter.ai/api/v1/providers"
        headers = {
            "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
            "HTTP-Referer": "http://localhost:5000"
        }
        response = requests.get(providers_url, headers=headers)
        provider_info = {}
        if response.status_code == 200 and provider:
            providers = response.json().get("data", [])
            for p in providers:
                if p.get("slug", "").lower() == provider.lower():
                    provider_info = {
                        "name": p.get("name"),
                        "latency": p.get("latency"),
                        "throughput": p.get("throughput"),
                        "uptime": p.get("uptime"),
                        "status_page_url": p.get("status_page_url"),
                    }
                    break

        return {
            "chat_response": chat_response,
            "token_usage": usage, # Pass the raw usage object
            "provider_info": provider_info
        }

    def chat_with_all_providers(self, message: str, to_guide_bot = ""):
        """
        Sends the same message to all providers in `self.list_of_providers`.

        This method is for comparative testing. It iterates through the
        provider list, calls `chat_with_provider` for each one, and
        records the response and the time taken. The results are stored
        in `self.report_list` and `self.time_taken_by_each_provider`.

        Args:
            message (str): The single prompt to send to all providers.
            to_guide_bot (str, optional): Additional instructions for the bot
                for this test. Defaults to "".

        Returns:
            List[Any]: The `self.report_list`, containing a list of
                       [provider_slug, response_dict] pairs.
        """
        provider = "Unknown" # Define for error logging
        try:
            for provider in self.list_of_providers:
                start = time.time()
                self.report_list.append([provider, self.chat_with_provider(message, provider, to_guide_bot)])
                print(provider, round(time.time() - start, 2), "sec")
                self.time_taken_by_each_provider.append([provider, round(time.time() - start, 2)])
            return self.report_list
        except Exception as e:
            print(f"Provider '{provider}' failed. Trying next provider. Error: {e}")

    def generate_report(self, report_list = []):
        """
        Generates a qualitative, AI-driven report comparing provider performance.

        This method takes the raw response data (from `chat_with_all_providers`)
        and the timing data, then sends it to a high-capability model
        (Llama-3.1-70b via Groq) for analysis. It uses structured
        output (Pydantic) to get a JSON report that ranks providers
        based on quality, speed, and other metrics.

        Args:
            report_list (List, optional): The list of provider responses
                to analyze. Typically, this is the output from
                `chat_with_all_providers()`.

        Returns:
            ProviderSummary: A Pydantic object (which acts like a dict)
                             containing the structured qualitative report.
        """
        class ProviderSummary(BaseModel):
            best_provider: Optional[str] = Field(None, description="Provider that performed best overall considering all metrics such as response time and token usage.")
            best_provider_reason: Optional[str] = Field(None, description="Reason explaining why this provider is considered the best overall.")
            fastest_provider: Optional[str] = Field(None, description="Provider that responded the fastest among all tested models.")
            fastest_reason: Optional[str] = Field(None, description="Explanation for why this provider is identified as the fastest.")
            slowest_provider: Optional[str] = Field(None, description="Provider that took the longest time to respond.")
            slowest_reason: Optional[str] = Field(None, description="Reason explaining why this provider had the slowest response.")
            best_response_provider: Optional[str] = Field(None, description="Provider that generated the best or most efficient response (e.g., concise, relevant, or token-efficient).")
            best_response_reason: Optional[str] = Field(None, description="Explanation for why this provider’s response is considered the best.")
            best_response_quality: Optional[str] = Field(None, description="See the quality of response and tell which one is best among all not the tokens not the time but just quality of response")
            best_response_quality_reason: Optional[str] = Field(None, description="Reason of provider u have choosen to get the best quality response 'best_response_quality")
            overall_best_provider: Optional[str] = Field(None, description="Final provider chosen after combining all factors like speed, quality, and token efficiency.")
            overall_reason: Optional[str] = Field(None, description="Summary reason describing why the chosen provider stands as the overall best performer.")
            all_providers_summary: Optional[Dict[str, str]] = Field(None, description="Dictionary mapping each provider name to a brief summary or reason about its performance.")

        groq = ChatGroq(model="llama-3.1-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))
        prompt = f"""
        These are the reponse from the different providers of model='z-ai/glm-4.6', and u have to generate the detailed report summary of this whole list tell us which provider is bests fastest and better or in different field which provider is better fill the schema fully
        This is the input: {report_list}
        and this is the time taken for each providers: {self.time_taken_by_each_provider} in secs
        """
        structure_groq = groq.with_structured_output(ProviderSummary)
        return structure_groq.invoke(prompt)
    
    def set_provider(self, provider: str = None):
        """
        Sets the active provider for chat and testing methods.

        This is a simple setter method that updates the
        `self.current_provider` attribute. This attribute is then
        used by `just_chat()` and `check_provider()` to determine
        which provider to send requests to.

        Args:
            provider (str, optional): The provider slug (e.g., 'z-ai') to
                set as the default for subsequent calls. Defaults to None.
        """
        self.current_provider = provider


    def just_chat(self):
        """
        Starts an interactive, continuous chat session in the console.

        This method runs a "REPL" (Read-Eval-Print Loop) that allows
        you to chat continuously with the provider specified by
        `self.current_provider`. It maintains a short-term conversational
        memory (`self.memory_context`) and logs every turn (input,
        output, time, tokens) to a 'chat_logs.json' file.

        The chat session continues until the user inputs 'q'.
        """
        message = ""
        log_file = "chat_logs.json"

        try:
            with open(log_file, "r", encoding="utf-8") as f:
                all_logs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            all_logs = {}

        # Ensure the key for the current provider exists and is a list
        if self.current_provider not in all_logs or not isinstance(all_logs.get(self.current_provider), list):
            all_logs[self.current_provider] = []

        while message != 'q':
            print()
            message = input("Input: ")
            if message == 'q':
                break

            start = time.time()
            final_message = (
                f"User's last messages for context: {self.memory_context}\n"
                f"User's current message: {message}"
            )

            result = self.chat_with_provider(message=final_message, provider=self.current_provider)
            reply = result["chat_response"]
            total_time = round(time.time() - start, 2)
            usage_dict = usage_to_dict(result.get("token_usage"))

            entry = {
                "input": message,
                "output": reply,
                "response_time_sec": total_time,
                "token_usage": usage_dict, 
                "provider_info": result.get("provider_info", {}),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            all_logs[self.current_provider].append(entry)
            self.memory_context.append(f"input: {message}, output: {reply}")
            if len(self.memory_context) > 5:
                self.memory_context.pop(0)

            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(all_logs, f, indent=4, default=str, ensure_ascii=False)

            print("[bold green]Response Time:[/bold green]", total_time, "sec")
            print(reply)


    def check_provider(self, question_list=[]):
        """
        Tests the *currently set* provider against a list of questions.

        This method is for benchmarking a single, specific provider
        (defined by `self.current_provider`). It iterates through a
        list of predefined or user-supplied questions, sends each one
        to the provider, and prints the response and time taken.
        All results are logged to 'chat_logs.json'.

        Args:
            question_list (list, optional): A list of question strings
                to test. If empty, a default set of technical
                questions is used. Defaults to [].
        """
        if len(question_list) == 0:
            question_list = [
                "Explain how the attention mechanism works in transformer models and why it outperforms RNNs for long sequences.",
                "Write a Python function to remove duplicates from a list while maintaining order, and explain its time complexity.",
                "Describe how you would design a scalable architecture for a real-time AI chatbot with low latency.",
                "Compare the advantages and disadvantages of quantization in large language models.",
                "Summarize in 3 lines how vector databases improve retrieval-augmented generation (RAG) systems."
            ]

        log_file = "chat_logs.json"

        try:
            with open(log_file, "r", encoding="utf-8") as f:
                all_logs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            all_logs = {}

        # Ensure the key for the current provider exists and is a list
        if self.current_provider not in all_logs or not isinstance(all_logs.get(self.current_provider), list):
            all_logs[self.current_provider] = []


        for message in question_list:
            print(f"[cyan]Sending question: {message[:50]}...[/cyan]")
            start = time.time()
            final_message = (
                f"User's last messages for context: {self.memory_context}\n"
                f"User's current message: {message}"
            )

            result = self.chat_with_provider(message=final_message, provider=self.current_provider)
            reply = result["chat_response"]
            total_time = round(time.time() - start, 2)
            usage_dict = usage_to_dict(result.get("token_usage"))

            entry = {
                "input": message,
                "output": reply,
                "response_time_sec": total_time,
                "token_usage": usage_dict, 
                "provider_info": result.get("provider_info", {})
            }

            all_logs[self.current_provider].append(entry)
            self.memory_context.append(f"input: {message}, output: {reply}")
            if len(self.memory_context) > 5:
                self.memory_context.pop(0)

            try:
                with open(log_file, "w", encoding="utf-8") as f:
                    json.dump(all_logs, f, indent=4, default=str, ensure_ascii=False)
            except Exception as e:
                print(f"[bold red]Failed to write log file: {e}[/bold red]")


            print("[bold green]Response Time:[/bold green]", total_time, "sec")
            print(reply)
            print("---") # Add separator

    def check_all_provider(self, question_list = []):
        """
        Runs a full benchmark of all providers against all questions.

        This is the top-level testing method. It iterates through every
        provider in `self.list_of_providers`. For each provider, it:
        1. Sets it as the active provider using `set_provider()`.
        2. Runs the *entire* list of questions against it using `check_provider()`.

        This populates the 'chat_logs.json' file with comprehensive
        performance data for all providers.

        Args:
            question_list (list, optional): The list of question strings
                to test. If empty, `check_provider` will use its
                default list. Defaults to [].
        """
        for provider in self.list_of_providers:
            print(f"\n[bold magenta]=== Testing Provider: {provider} ===[/bold magenta]\n")
            self.set_provider(provider) # Call the method
            self.check_provider(question_list)
            
    def _calculate_average(self, num_list: List[float | int]) -> float:
        """
        [Private] Calculates the average of a list of numbers safely.

        Args:
            num_list (List[float | int]): A list of numbers.

        Returns:
            float: The average of the list. Returns 0.0 if the
                   list is empty.
        """
        if not num_list:
            return 0.0
        return sum(num_list) / len(num_list)

    def generate_numerical_report(self, input_file="chat_logs.json", output_file="numerical_report.json"):
        """
        Generates a numerical summary report from the 'chat_logs.json' file.

        This method reads the detailed log file (created by `check_provider`
        or `just_chat`), aggregates all entries for each provider,
        and calculates the average response time, average prompt tokens,
        average completion tokens, and average total tokens.

        The final, clean summary is saved to a new JSON file.

        Args:
            input_file (str, optional): The path to the source log file.
                Defaults to "chat_logs.json".
            output_file (str, optional): The path to save the aggregated
                numerical report. Defaults to "numerical_report.json".

        Returns:
            dict: A dictionary containing the numerical report, with provider
                  names as keys and their average metrics as values. Returns
                  None if the input file is not found.
        """
        # 1. Load the log data
        try:
            with open(input_file, "r", encoding="utf-8") as f:
                all_logs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            print(f"[bold red]Error: Log file '{input_file}' not found or is empty.[/bold red]")
            return None

        numerical_report = {}

        # 2. Iterate over each provider in the log
        for provider, entries in all_logs.items():
            if not isinstance(entries, list): # Skip if data is malformed (e.g., "null")
                continue

            # Initialize lists to store numbers for this provider
            response_times = []
            prompt_tokens_list = []
            completion_tokens_list = []
            total_tokens_list = []

            # 3. Iterate over every log entry for the provider
            for entry in entries:
                if not isinstance(entry, dict): # Skip if entry isn't a valid log
                    continue

                # --- Extract Numerical Keys ---

                # A. Extract response time
                if isinstance(entry.get("response_time_sec"), (int, float)):
                    response_times.append(entry["response_time_sec"])

                # B. Extract token usage
                token_usage = entry.get("token_usage")
                if isinstance(token_usage, dict):
                    if isinstance(token_usage.get("prompt_tokens"), int):
                        prompt_tokens_list.append(token_usage["prompt_tokens"])
                    if isinstance(token_usage.get("completion_tokens"), int):
                        completion_tokens_list.append(token_usage["completion_tokens"])
                    if isinstance(token_usage.get("total_tokens"), int):
                        total_tokens_list.append(token_usage["total_tokens"])

            # 4. Calculate averages for the provider
            avg_response_time = self._calculate_average(response_times)
            avg_prompt_tokens = self._calculate_average(prompt_tokens_list)
            avg_completion_tokens = self._calculate_average(completion_tokens_list)
            avg_total_tokens = self._calculate_average(total_tokens_list)

            # 5. Build the report for this provider
            numerical_report[provider] = {
                "total_requests_logged": len(entries),
                "average_response_time_sec": round(avg_response_time, 2),
                "average_prompt_tokens": round(avg_prompt_tokens, 2),
                "average_completion_tokens": round(avg_completion_tokens, 2),
                "average_total_tokens": round(avg_total_tokens, 2)
            }

        # 6. Save the new report to a file
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(numerical_report, f, indent=4, default=str, ensure_ascii=False)
            print(f"[bold green]Successfully generated numerical report at '{output_file}'[/bold green]")
        except Exception as e:
            print(f"[bold red]Failed to write numerical report: {e}[/bold red]")

        return numerical_report


# --- Your execution code ---
chat = ChatWithOpenRouter(
    personal_persona = (
        "I’m a clingy, emotionally expressive person who loves staying connected. "
        "I get attached easily, care deeply, and often overthink small things. "
        "Curiosity drives me—I always want to know how things work, why people act a certain way, "
        "and what lies beneath the surface of every idea or emotion."
    ),
    bot_persona = (
        "I’m a friendly, cheerful conversationalist with high. energy and a sharp brain. "
        "I respond quickly, keep the vibe light, and try to make others feel comfortable. "
        "Even when I joke around, I stay clear and to the point—never dragging answers. "
        "Basically, a happy buddy who’s fast, smart, and fun to talk to."
    ),
    list_of_providers=['deepinfra/fp4', 'atlas-cloud/fp8', 'mancer/fp8', 'parasail/fp8', 'siliconflow/fp8', 'fireworks', 'gmicloud/bf16', 'baseten/fp4', 'novita/bf16', 'z-ai']
)

# 1. Run your tests to create the chat_logs.json
chat.check_all_provider()

# 2. After it's done, generate the numerical report
chat.generate_numerical_report()