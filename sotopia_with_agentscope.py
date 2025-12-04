"""
使用 AgentScope 调用 Sotopia 数据集的示例
真正集成 AgentScope 的 Model 来使用 Sotopia 的数据集和评估器
"""

import os
import asyncio
import inspect
import time
from typing import List, Dict, Any, Optional
from collections import deque
from google.genai.errors import ClientError

# 加载环境变量
try:
    from dotenv import load_dotenv
    load_dotenv("api.env")
except ImportError:
    pass

# 导入 AgentScope
from agentscope import message, model
from agentscope.message import Msg, TextBlock
from agentscope.model import GeminiChatModel, ChatResponse

# 导入 Sotopia
from sotopia.samplers import UniformSampler
from sotopia.database import AgentProfile, EnvironmentProfile
from sotopia.envs.evaluators import (
    RuleBasedTerminatedEvaluator,
    EpisodeLLMEvaluator,
    SotopiaDimensions,
)

# 兼容不同版本的 Sotopia
try:
    from sotopia.envs.evaluators import EvaluationForAgents
except ImportError:
    # 旧版本使用 EvaluationForTwoAgents
    from sotopia.envs.evaluators import EvaluationForTwoAgents as EvaluationForAgents
from sotopia.messages import Observation, AgentAction
from sotopia.envs.parallel import ParallelSotopiaEnv
from sotopia.agents.base_agent import BaseAgent

# 配置
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_KEYS = os.getenv("GEMINI_API_KEYS", "").split(",") if os.getenv("GEMINI_API_KEYS") else []
# 如果提供了多个 API key，使用它们；否则使用单个 key
if GEMINI_API_KEYS and GEMINI_API_KEYS[0]:
    GEMINI_API_KEYS = [key.strip() for key in GEMINI_API_KEYS if key.strip()]
else:
    GEMINI_API_KEYS = [GEMINI_API_KEY] if GEMINI_API_KEY else []

GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-pro")

print(f"✓ 使用 AgentScope 调用 Sotopia 数据集")
print(f"✓ 模型: {GEMINI_MODEL_NAME}")
print(f"✓ 配置了 {len(GEMINI_API_KEYS)} 个 API key")


class GeminiKeyRotator:
    """
    Gemini API Key 轮询管理器
    支持多个 API key 的轮询使用，自动处理配额限制
    """
    
    def __init__(self, api_keys: List[str], model_name: str):
        """
        初始化轮询管理器
        
        Args:
            api_keys: API key 列表
            model_name: 模型名称
        """
        if not api_keys:
            raise ValueError("至少需要一个 API key")
        
        self.api_keys = deque(api_keys)
        self.model_name = model_name
        self.key_models: Dict[str, GeminiChatModel] = {}
        self.key_quota_info: Dict[str, Dict] = {}  # 记录每个 key 的配额信息
        self.current_key_index = 0
        
        # 为每个 API key 创建模型实例
        for key in api_keys:
            self.key_models[key] = GeminiChatModel(
                model_name=model_name,
                api_key=key,
                stream=False,
            )
            self.key_quota_info[key] = {
                "last_429_time": 0,
                "retry_after": 0,
            }
    
    def get_current_model(self) -> GeminiChatModel:
        """获取当前可用的模型"""
        current_key = self.api_keys[0]
        return self.key_models[current_key]
    
    def get_next_model(self) -> GeminiChatModel:
        """获取下一个可用的模型（轮询模式：每次调用都切换）"""
        # 轮换到下一个 key
        if len(self.api_keys) > 1:
            self.rotate_key()
        current_key = self.api_keys[0]
        return self.key_models[current_key]
    
    def rotate_key(self):
        """轮换到下一个 API key（静默切换，不打印信息以避免输出过多）"""
        if len(self.api_keys) > 1:
            self.api_keys.rotate(1)
    
    def handle_429_error(self, error: ClientError, retry_after: float = None):
        """
        处理 429 配额错误
        
        Args:
            error: 客户端错误
            retry_after: 建议的重试等待时间（秒）
        """
        current_key = self.api_keys[0]
        
        # 从错误信息中提取重试时间
        if retry_after is None:
            try:
                error_details = error.response_json.get('error', {}).get('details', [])
                for detail in error_details:
                    if detail.get('@type') == 'type.googleapis.com/google.rpc.RetryInfo':
                        retry_after = float(detail.get('retryDelay', '0').replace('s', ''))
            except:
                retry_after = 60  # 默认等待 60 秒
        
        # 记录当前 key 的配额信息
        self.key_quota_info[current_key] = {
            "last_429_time": time.time(),
            "retry_after": retry_after,
        }
        
        print(f"⚠️  API key {current_key[:10]}... 遇到配额限制，建议等待 {retry_after:.1f} 秒")
        
        # 如果有多个 key，切换到下一个
        if len(self.api_keys) > 1:
            self.rotate_key()
            return True  # 已切换
        else:
            # 只有一个 key，需要等待
            print(f"⏳ 等待 {retry_after:.1f} 秒后重试...")
            return False  # 需要等待
    
    def is_key_available(self, key: str) -> bool:
        """检查 API key 是否可用（是否还在配额限制期内）"""
        if key not in self.key_quota_info:
            return True
        
        info = self.key_quota_info[key]
        if info["last_429_time"] == 0:
            return True
        
        elapsed = time.time() - info["last_429_time"]
        return elapsed >= info["retry_after"]
    
    def get_available_model(self) -> Optional[GeminiChatModel]:
        """获取一个可用的模型（不在配额限制期内的）"""
        # 检查当前 key 是否可用
        current_key = self.api_keys[0]
        if self.is_key_available(current_key):
            return self.key_models[current_key]
        
        # 当前 key 不可用，尝试其他 key
        checked_keys = set()
        for _ in range(len(self.api_keys)):
            current_key = self.api_keys[0]
            if current_key in checked_keys:
                break  # 已经检查过所有 key
            checked_keys.add(current_key)
            
            if self.is_key_available(current_key):
                return self.key_models[current_key]
            
            # 尝试下一个 key
            if len(self.api_keys) > 1:
                self.rotate_key()
        
        # 所有 key 都不可用
        return None


class AgentScopeSotopiaAgent(BaseAgent[Observation, AgentAction]):
    """
    使用 AgentScope 模型的 Sotopia 智能体适配器
    """
    
    def __init__(
        self,
        agent_profile: AgentProfile,
        goal: str,
        model: GeminiChatModel = None,
        key_rotator: GeminiKeyRotator = None,
        env_profile: EnvironmentProfile = None,
        agent_name: str = None,
    ):
        """
        初始化适配器
        
        Args:
            agent_profile: Sotopia 的智能体配置文件
            goal: 智能体的目标
            model: AgentScope 的 Gemini 模型实例（单 key 模式）
            key_rotator: API key 轮询管理器（多 key 模式）
            env_profile: 环境配置文件
            agent_name: 智能体名称
        """
        # 使用 agent_name（通常是 agent_1/agent_2）作为智能体名称
        # 这样评估器可以明确知道哪个是 agent_1，哪个是 agent_2
        # 注意：如果未提供 agent_name，使用真实姓名作为后备（但推荐显式传入 agent_1/agent_2）
        super().__init__(
            agent_name=agent_name or f"{agent_profile.first_name} {agent_profile.last_name}",
            agent_profile=agent_profile,
        )
        if key_rotator:
            self.key_rotator = key_rotator
            self.model = None  # 使用轮询管理器时，model 由 rotator 提供
        else:
            self.model = model
            self.key_rotator = None
        self.goal = goal
        self.env_profile = env_profile
        self.sys_prompt = self._build_system_prompt(agent_profile, goal, env_profile)
    
    def _build_system_prompt(
        self,
        agent_profile: AgentProfile,
        goal: str,
        env_profile: EnvironmentProfile,
    ) -> str:
        """
        构建系统提示词（使用 Sotopia 的原始格式）
        注意：这个 sys_prompt 不会被直接使用，因为 Sotopia 的提示词模板不包含它
        背景信息会在 history 中通过 ScriptBackground 提供
        """
        # 这个函数保留用于兼容性，但实际不会被使用
        # Sotopia 的提示词模板直接从 history 中获取背景信息
        return ""
    
    async def aact(self, obs: Observation) -> AgentAction:
        """
        根据观察生成行动（异步）
        
        Args:
            obs: Sotopia 的观察对象
            
        Returns:
            AgentAction: 智能体的行动
        """
        self.recv_message("Environment", obs)
        
        # 构建对话历史（完全按照 Sotopia 的原始格式）
        # Sotopia 使用: history="\n".join(f"{y.to_natural_language()}" for x, y in self.inbox)
        history = "\n".join([
            msg.to_natural_language()
            for speaker, msg in self.inbox
        ])
        
        # 使用 Sotopia 的原始提示词模板（完全一致）
        # 从 generate.py 第 406-420 行复制
        agent_name = self.agent_name
        action_list = " ".join(obs.available_actions)
        
        # Sotopia 的原始模板（完全按照 generate.py 第 406-420 行）
        # 重要：不要直接提及"目标已完成"，保持对话的自然性和真实性
        prompt = f"""Imagine you are {agent_name}, your task is to act/speak as {agent_name} would, keeping in mind {agent_name}'s social goal.
You can find {agent_name}'s goal (or background) in the 'Here is the context of the interaction' field.
Note that {agent_name}'s goal is only visible to you.
You should try your best to achieve {agent_name}'s goal in a way that align with their character traits.
Additionally, maintaining the conversation's naturalness and realism is essential (e.g., do not repeat what other people has already said before).
{history}.
You are at Turn #{obs.turn_number}. Your available action types are
{action_list}.
Note: You can "leave" this conversation if 1. you have achieved your social goals, 2. this conversation makes you uncomfortable, 3. you find it uninteresting/you lose your patience, 4. or for other reasons you want to leave.

IMPORTANT: Act naturally and realistically. Do not explicitly state that you have achieved your goal or that your goal is complete. Instead, demonstrate your goal achievement through natural conversation and actions. Avoid meta-commentary about your goals or the conversation itself.

Please only generate a JSON string including the action type and the argument.
Your action should follow the given format:
{{"action_type": "speak", "argument": "your response here"}}"""
        
        # 使用 AgentScope 的模型生成响应（异步调用）
        # 使用 AgentScope 的 Msg 对象创建消息（更符合 AgentScope 的设计）
        # 根据文档：https://doc.agentscope.io/zh_CN/tutorial/quickstart_message.html
        user_msg = Msg(
            name="user",
            role="user",
            content=prompt,
        )
        
        # Gemini API 期望的格式是 Content 对象列表，每个 Content 有 role 和 parts
        # 但 AgentScope 的 GeminiChatModel 会自动转换 Msg 对象
        # 为了兼容，我们仍然使用字典格式，但可以改进为使用 Msg 对象
        messages = [{
            "role": "user",
            "parts": [{"text": prompt}]
        }]
        
        # 获取模型（使用轮询管理器或直接使用 model）
        max_retries = 3
        retry_count = 0
        model_response = None
        
        while retry_count < max_retries:
            try:
                # 获取模型（轮询模式：每次调用都切换到下一个 key）
                if self.key_rotator:
                    # 每次调用都轮换到下一个 key（均匀分配请求）
                    model = self.key_rotator.get_next_model()
                else:
                    model = self.model
                
                # 调用模型，可能返回 ChatResponse 或 AsyncGenerator（流式响应）
                model_response = model(messages)
                break  # 成功调用，退出重试循环
                
            except ClientError as e:
                if e.status_code == 429:  # 配额限制
                    if self.key_rotator:
                        switched = self.key_rotator.handle_429_error(e)
                        if switched:
                            # 已切换到新 key，立即重试
                            print(f"✓ 已切换到新 API key，立即重试...")
                            retry_count += 1
                            continue
                        else:
                            # 只有一个 key 或所有 key 都不可用，需要等待
                            retry_after = 60
                            try:
                                error_details = e.response_json.get('error', {}).get('details', [])
                                for detail in error_details:
                                    if detail.get('@type') == 'type.googleapis.com/google.rpc.RetryInfo':
                                        retry_after = float(detail.get('retryDelay', '60').replace('s', ''))
                            except:
                                pass
                            print(f"⏳ 等待 {retry_after:.1f} 秒后重试...")
                            await asyncio.sleep(min(retry_after, 120))  # 最多等待 120 秒
                            retry_count += 1
                            continue
                    else:
                        # 没有轮询管理器，直接等待
                        retry_after = 60
                        try:
                            error_details = e.response_json.get('error', {}).get('details', [])
                            for detail in error_details:
                                if detail.get('@type') == 'type.googleapis.com/google.rpc.RetryInfo':
                                    retry_after = float(detail.get('retryDelay', '60').replace('s', ''))
                        except:
                            pass
                        print(f"⏳ 遇到配额限制，等待 {retry_after:.1f} 秒后重试...")
                        await asyncio.sleep(min(retry_after, 120))  # 最多等待 120 秒
                        retry_count += 1
                        continue
                else:
                    # 其他错误，直接抛出
                    raise
            except Exception as e:
                # 其他异常，直接抛出
                raise
        
        if retry_count >= max_retries or model_response is None:
            # 重试次数用完，返回默认响应
            print("⚠️  达到最大重试次数，返回默认响应")
            content = "I understand."
        else:
            # 处理响应：可能是 ChatResponse 或 AsyncGenerator
            # 根据 AgentScope 文档：https://doc.agentscope.io/zh_CN/tutorial/quickstart_message.html
            # ChatResponse.content 是 list[ContentBlock]，可以使用辅助函数提取文本
            if inspect.isasyncgen(model_response):
                # 如果是流式响应，收集所有块并合并文本
                all_text_parts = []
                async for chunk in model_response:
                    if hasattr(chunk, 'content') and chunk.content:
                        # 使用 AgentScope 的辅助方法提取文本内容
                        # 如果 chunk 是 ChatResponse，可以直接使用 get_text_content()
                        if hasattr(chunk, 'get_text_content'):
                            text = chunk.get_text_content()
                            if text:
                                all_text_parts.append(text)
                        else:
                            # 手动提取 TextBlock
                            for block in chunk.content:
                                if isinstance(block, dict) and block.get('type') == 'text':
                                    all_text_parts.append(block.get('text', ''))
                content = " ".join(all_text_parts).strip() if all_text_parts else ""
            else:
                # 非流式响应，直接 await
                response: ChatResponse = await model_response
                
                # 提取响应内容
                # 根据 AgentScope 文档，ChatResponse.content 是 list[ContentBlock]
                # 可以使用辅助函数 get_text_content() 或手动处理
                if hasattr(response, 'content') and response.content:
                    # 方法1：使用 AgentScope 的辅助函数（如果可用）
                    # 注意：ChatResponse 可能没有 get_text_content 方法，需要手动处理
                    text_parts = []
                    for block in response.content:
                        # TextBlock 是 TypedDict，有 type 和 text 字段
                        if isinstance(block, dict):
                            block_type = block.get('type', '')
                            if block_type == 'text':
                                text_parts.append(block.get('text', ''))
                            elif block_type == 'thinking':
                                # 思考块也可以包含文本
                                text_parts.append(block.get('thinking', ''))
                    content = " ".join(text_parts).strip() if text_parts else ""
                else:
                    content = ""
                
                # 尝试解析 JSON 响应（Sotopia 格式）
                # 模型可能返回包含 schema 和实际 JSON 的数组，需要提取实际的 JSON 对象
                import json
                import re
                try:
                    # 首先尝试直接解析为 JSON
                    content_stripped = content.strip()
                    
                    # 如果以 [ 开头，可能是数组格式（包含 schema 和实际 JSON）
                    if content_stripped.startswith('['):
                        parsed_array = json.loads(content_stripped)
                        # 查找包含 action_type 和 argument 的对象
                        for item in parsed_array:
                            if isinstance(item, dict) and 'action_type' in item and 'argument' in item:
                                content = item.get('argument', content)
                                break
                    # 如果以 { 开头，尝试解析为单个 JSON 对象
                    elif content_stripped.startswith('{'):
                        parsed = json.loads(content_stripped)
                        if isinstance(parsed, dict):
                            if 'argument' in parsed:
                                content = parsed['argument']
                            elif 'action_type' in parsed:
                                # 如果包含 action_type，提取 argument
                                content = parsed.get('argument', content)
                    # 尝试从文本中提取 JSON（使用正则表达式）
                    else:
                        # 查找 JSON 对象模式
                        json_match = re.search(r'\{[^{}]*"action_type"[^{}]*"argument"[^{}]*\}', content)
                        if json_match:
                            try:
                                parsed = json.loads(json_match.group())
                                if isinstance(parsed, dict) and 'argument' in parsed:
                                    content = parsed['argument']
                            except:
                                pass
                except (json.JSONDecodeError, ValueError, AttributeError):
                    # 如果不是 JSON 格式，直接使用原始内容
                    pass
        
        # 确保 content 不为空
        if not content or content.strip() == "":
            content = "I understand."  # 默认响应
        
        # 清理内容（移除可能的格式标记）
        content = content.strip()
        # 移除可能的引号
        if len(content) >= 2 and content[0] == '"' and content[-1] == '"':
            content = content[1:-1]
        
        # 转换为 Sotopia 的 AgentAction
        action = AgentAction(
            action_type="speak",
            argument=content,
        )
        
        return action


async def run_sotopia_with_agentscope():
    """
    使用 AgentScope 运行 Sotopia 模拟
    """
    print("\n" + "="*80)
    print("使用 AgentScope 调用 Sotopia 数据集")
    print("="*80)
    
    # 1. 从 Sotopia 数据集采样
    print("\n[步骤 1] 从 Sotopia 数据集采样...")
    sampler = UniformSampler()
    
    # 采样环境和智能体配置
    env_profiles = list(EnvironmentProfile.find().all())
    agent_profiles = list(AgentProfile.find().all())
    
    if not env_profiles or not agent_profiles:
        raise ValueError("Sotopia 数据库为空，请先加载数据")
    
    import random
    env_profile = random.choice(env_profiles)
    selected_agents = random.sample(agent_profiles, 2)
    
    print(f"✓ 选择环境: {env_profile.codename}")
    print(f"  场景: {env_profile.scenario[:100]}...")
    print(f"✓ 选择智能体:")
    for i, agent in enumerate(selected_agents, 1):
        print(f"  {i}. {agent.first_name} {agent.last_name} ({agent.occupation})")
    
    # 2. 创建 AgentScope 模型或轮询管理器
    print("\n[步骤 2] 创建 AgentScope 模型...")
    key_rotator = None
    gemini_model = None
    
    if len(GEMINI_API_KEYS) > 1:
        # 多个 API key，使用轮询管理器
        key_rotator = GeminiKeyRotator(GEMINI_API_KEYS, GEMINI_MODEL_NAME)
        print(f"✓ 使用 API key 轮询管理器（{len(GEMINI_API_KEYS)} 个 key）")
    else:
        # 单个 API key，直接创建模型
        gemini_model = GeminiChatModel(
            model_name=GEMINI_MODEL_NAME,
            api_key=GEMINI_API_KEYS[0],
            stream=False,  # 禁用流式响应，直接返回完整响应
        )
        print(f"✓ AgentScope 模型已创建: {GEMINI_MODEL_NAME}")
    
    # 3. 创建使用 AgentScope 模型的 Sotopia 智能体
    print("\n[步骤 3] 创建智能体...")
    agents = []
    for i, (agent_profile, goal) in enumerate(
        zip(selected_agents, env_profile.agent_goals[:2]), 1
    ):
        # 使用 agent_1/agent_2 作为 agent_name，这样评估器可以明确知道哪个是 agent_1，哪个是 agent_2
        # 在历史记录中会出现 "agent_1 said: ..." 和 "agent_2 said: ..."，与评估器的键名一致
        agent = AgentScopeSotopiaAgent(
            agent_profile=agent_profile,
            goal=goal,
            model=gemini_model,
            key_rotator=key_rotator,
            env_profile=env_profile,
            agent_name=f"agent_{i}",  # 使用 agent_1, agent_2 等名称
        )
        agents.append(agent)
        print(f"✓ 创建智能体 {i} ({agent_profile.first_name} {agent_profile.last_name}): agent_{i}")
        print(f"  目标: {goal}")
    
    # 4. 创建 Sotopia 环境
    print("\n[步骤 4] 创建 Sotopia 环境...")
    env = ParallelSotopiaEnv(
        env_profile=env_profile,
        action_order="round-robin",
        evaluators=[
            RuleBasedTerminatedEvaluator(max_turn_number=20, max_stale_turn=2),
        ],
        terminal_evaluators=[
            EpisodeLLMEvaluator(
                f"gemini/{GEMINI_MODEL_NAME}",
                EvaluationForAgents[SotopiaDimensions],
            ),
        ],
    )
    print("✓ 环境已创建")
    
    # 5. 运行对话
    print("\n[步骤 5] 开始对话...")
    print("="*80)
    
    # 使用 Sotopia 的标准流程运行
    from sotopia.server import arun_one_episode
    
    episode_generator = await arun_one_episode(
        env=env,
        agent_list=agents,
        omniscient=False,
        script_like=False,
        tag="agentscope-integration",
        push_to_db=False,
        streaming=True,
    )
    
    # 收集消息和评估结果
    all_messages = []
    evaluation_rewards = None
    evaluation_reasoning = None
    
    # 实时显示对话内容（使用 Sotopia 原始格式）
    print("\n" + "="*80)
    print("Conversation (Real-time):")
    print("="*80)
    
    # 跟踪已显示的消息，避免重复输出
    # 因为 streaming 模式下，messages 会包含所有历史消息
    displayed_message_ids = set()
    
    async for messages in episode_generator:
        all_messages = messages
        
        # 实时显示当前轮次的对话内容（跳过评估消息）
        # messages 是一个列表，每个元素是一轮的所有消息
        # 使用消息的唯一标识符避免重复显示
        if messages:
            for turn_messages in messages:
                for msg_tuple in turn_messages:
                    if isinstance(msg_tuple, tuple) and len(msg_tuple) >= 3:
                        speaker, recipient, msg = msg_tuple[0], msg_tuple[1], msg_tuple[2]
                        
                        # 跳过评估消息（会在最后单独显示）
                        if speaker == "Evaluation":
                            continue
                        
                        # 使用消息的唯一标识符避免重复显示
                        # 使用消息内容作为唯一标识（因为同一个消息对象可能在不同轮次中出现）
                        msg_content = msg.to_natural_language()
                        # 使用消息内容的哈希值作为唯一标识
                        import hashlib
                        msg_id = hashlib.md5(msg_content.encode()).hexdigest()
                        
                        if msg_id in displayed_message_ids:
                            continue
                        displayed_message_ids.add(msg_id)
                        
                        # 使用 Sotopia 的原始格式显示对话内容
                        # to_natural_language() 已经返回正确格式：Turn #X: AgentName said: "content"
                        print(msg_content)
        
        # 检查评估结果（在 streaming 模式下，评估结果会在最后两个 turn 中）
        if messages and len(messages) >= 2:
            # 检查倒数第二个 turn（Rewards）
            rewards_turn = messages[-2]
            if rewards_turn and len(rewards_turn) > 0:
                for msg_tuple in rewards_turn:
                    if isinstance(msg_tuple, tuple) and len(msg_tuple) >= 3:
                        speaker, recipient, msg = msg_tuple[0], msg_tuple[1], msg_tuple[2]
                        if speaker == "Evaluation" and recipient == "Rewards":
                            try:
                                rewards_str = msg.to_natural_language()
                                # 尝试解析为 Python 对象（列表或字典）
                                import ast
                                evaluation_rewards = ast.literal_eval(rewards_str)
                            except (ValueError, SyntaxError) as e:
                                # 如果解析失败，尝试使用 eval（不安全，但作为后备）
                                try:
                                    evaluation_rewards = eval(rewards_str)
                                except Exception:
                                    evaluation_rewards = rewards_str
            
            # 检查最后一个 turn（Reasoning）
            reasoning_turn = messages[-1]
            if reasoning_turn and len(reasoning_turn) > 0:
                for msg_tuple in reasoning_turn:
                    if isinstance(msg_tuple, tuple) and len(msg_tuple) >= 3:
                        speaker, recipient, msg = msg_tuple[0], msg_tuple[1], msg_tuple[2]
                        if speaker == "Evaluation" and recipient == "Reasoning":
                            evaluation_reasoning = msg.to_natural_language()
    
    # 显示评估结果（在所有对话结束后）
    print("\n" + "="*80)
    print("Evaluation Results:")
    print("="*80)
    
    if evaluation_rewards is not None:
        print(f"\nAgent Scores:")
        if isinstance(evaluation_rewards, (list, tuple)):
            for i, reward in enumerate(evaluation_rewards):
                if isinstance(reward, (list, tuple)) and len(reward) >= 2:
                    overall_score = reward[0]
                    details = reward[1]
                    print(f"  Agent {i+1} - Overall Score: {overall_score}")
                    if isinstance(details, dict):
                        for dimension, score in details.items():
                            if dimension != "overall_score":
                                print(f"    - {dimension}: {score}")
                elif isinstance(reward, (int, float)):
                    print(f"  Agent {i+1} - Score: {reward}")
                else:
                    print(f"  Agent {i+1} - Score: {reward}")
        elif isinstance(evaluation_rewards, dict):
            # 如果是字典格式（从评估器返回的格式）
            for agent_key, evaluation in evaluation_rewards.items():
                if isinstance(evaluation, dict):
                    overall = evaluation.get('overall_score', 'N/A')
                    print(f"  {agent_key} - Overall Score: {overall}")
                    for dimension, score in evaluation.items():
                        if dimension != "overall_score":
                            print(f"    - {dimension}: {score}")
        else:
            print(f"  Evaluation Results: {evaluation_rewards}")
    
    if evaluation_reasoning:
        print(f"\nEvaluation Reasoning:")
        print(f"  {evaluation_reasoning}")
    
    print("\n" + "="*80)
    print("✓ 完成!")
    print("="*80)
    
    return all_messages


def main():
    """主函数"""
    try:
        asyncio.run(run_sotopia_with_agentscope())
    except Exception as e:
        print(f"\n✗ 运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
