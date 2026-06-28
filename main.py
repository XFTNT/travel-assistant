import requests
import os
from tavily import TavilyClient
from openai import OpenAI
import re
from dotenv import load_dotenv
load_dotenv()
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含Thought和Action和prefer:

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]
Prefer: [用户的偏好]
Action的格式必须是以下之一:
1. 调用工具: function_name(arg_name="arg_value")
2. 结束任务: Finish[最终答案]

# 重要提示:
-每次只输出一次Thought-Action-Prefer
-Action必须在同一行，不要换行
-你的下一步计划要重点考虑是否符合用户的偏好，要符合用户的偏好
-当收集到足够信息可以回答用户问题时，必须使用Action: Finish[最终答案] g=格式结束
#-输出结束任务时候，会询问用户是否对推荐方案满意，如果不满意，则根据用户的回答再次思考并调整方案


请开始吧！
"""


def get_weather(city: str) -> str:
    """
    通过调用wttr.in API 查询真实的天气信息
    """
    # API 端点， 我们请求JSON格式的数据
    url = f"https://wttr.in/{city}?format=j1"

    try:
        #发起网络请求
        response = requests.get(url)
        #检查响应状态码是否为200（成功）
        response.raise_for_status()
        #解析返回的json数据
        data = response.json()

        #提取当前天气状况
        current_condition = data['current_condition'][0]
        weather_desc = current_condition['weatherDesc'][0]['value']
        temp_c = current_condition['temp_C']

        #格式化成自然语言返回
        return f"{city}当前天气：{weather_desc}，气温{temp_c}摄氏度"
    
    except requests.exceptions.RequestException as e:
        #处理网络错误
        return f"错误:查询天气时遇到的网络问题 = {e}"
    
    except (KeyError, IndexError) as e:
        #处理数据解析错误
        return f"错误:解析天气数据失败，可能是城市名称无效 - {e}"
    
def get_attraction(city: str, weather: str)-> str:
    """
    根据城市和天气，使用Tavily Search API 搜索并返回优化后的经典推荐。
    """
    #1. 从环境变量中读取API密钥
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误:未配置TAVILY_API_KEY环境变量"
    
    #2. 初始化TAVILY客户端
    tavily = TavilyClient(api_key=api_key)

    #3. 构造一个精确的查询
    query = f"'{city}'在'{weather}'天气下最值得去的旅游景点推荐及理由"

    try:
        #4. 调用API，include_answer=True会返回一个综合性回答
        response = tavily.search(query=query, search_depth="basic", include_answer=True)

        #5. Tavily返回的结果已经非常干净，可以直接使用
        #response['answer']是一个基于所有搜索结果的总结性回答
        if response.get("answer"):
            return response["answer"]
        
        #如果没有综合性回答。则格式化原始结果
        formatted_results = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}") 

        if not formatted_results:
            return "抱歉，没有找到相关的旅游景点推荐。"
        
        return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)
    except Exception as e:
        return f"错误:执行Tavily搜索时出现问题 -{e}"
    


available_tools = {
    "get_weather" : get_weather,
    "get_attraction" : get_attraction,
}






class OpenAICompatibleClient:
    """
    一个用于调用任何兼容OpenAI接口的LLM服务的客户端。
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        """调用LLM API来生成回应。"""
        print("正在调用大模型")
        try:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                stream = False
            )
            answer = response.choices[0].message.content
            print("大语言模型响应成功。")
            return answer
        
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return "错误:调用语言模型服务时出错。"
        



#-----1.配置LLM客户端 -----
API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_ID = os.getenv("MODEL_NAME")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

llm = OpenAICompatibleClient(
    model = MODEL_ID,
    api_key=API_KEY,
    base_url=BASE_URL
)

#---初始化---
user_prompt = "你好，请你帮我查询一下韩国大邱的天气，然后根据天气推荐一个合适的旅游景点，我的偏好是推荐的景点要有趣，省钱，因为是夏天，不太想去户外。"
prompt_history = [f"用户请求: {user_prompt}"]

print(f"用户输入：{user_prompt}\n" + "="*40)

#---3. 运行主循环 ---
for i in range(5): #设置最大循环次数
    print(f"---循环{i+1} ---\n")

    #3.1 构建prompt
    full_prompt = "\n".join(prompt_history)

    #3.2 调用LLM进行思考
    llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)
    #模型可能会输出多余的Thought-Action，需要截断
    match = re.search(r'(Thought:.*?Action:.*?Prefer:.*?)(?=\n\s*(?:Thought:|Action:|Observation:|Prefer:)|\Z)', llm_output, re.DOTALL)
    if match:
        truncated = match.group(1).strip()
        if truncated != llm_output.strip():
            llm_output = truncated
            print("已截断多余的Thought-Action对")
    print(f"模型输出:\n{llm_output}")
    prompt_history.append(llm_output)



    #3.3 解析并执行行动
    action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
    if not action_match:
        observation = "错误:未能解析到Action字段。请确保你的回复严格遵循'Tought: ... Action: ...'的格式"
        observation_str = f"observation: {observation}"
        print(f"{observation_str}\n" + "="*40)
        prompt_history.append(observation_str)
        continue
    action_str = action_match.group(1).strip()

    if action_str.startswith("Finish"):
        final_answer = re.match(r"Finish\[(.*)\]", action_str, re.DOTALL).group(1)
        print(f"任务完成，最终答案：{final_answer}")
        input_user = input("请问您是否满意，如果不满意请您给出建议: ")
        if input_user == "满意":
            break
        else:
            # 使用正则搜索，提取后面的建议
            match = re.search(r"(?:满意|不满意)[，,:：\s]*(.*)", input_user)
            
            if match:
                # 如果成功匹配到了，提取括号里的内容并去掉两端空格
                suggestion = match.group(1).strip()
            else:
                # 防御性编程：如果用户根本没打“不满意”三个字，直接输入了建议
                suggestion = input_user.strip()
                
            print(f"提取到的建议是：{suggestion}")
            prompt_history.append(f"Observation: 用户不满意，建议是：{suggestion}")
            continue
            # 接下来你可以把这个 suggestion 加回 prompt_history 里，让 Agent 重新思考
            # 比如: prompt_history.append(f"Observation: 用户不满意，建议是：{suggestion}")
            # continue

    tool_name = re.search(r"(\w+)\(", action_str).group(1)
    args_str = re.search(r"\((.*)\)", action_str).group(1)
    kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))
    if tool_name in available_tools:
        observation = available_tools[tool_name](**kwargs)
    else:
        observation = f"错误:未定义工具'{tool_name}'"

    #3.4 记录观察结果
    observation_str = f"Observation: {observation}"
    print(f"{observation_str}\n" + "="*40)
    prompt_history.append(observation_str)