"""
集成 AgentScope 和 Sotopia 的示例脚本
使用 AgentScope 的配置（Gemini API）来调用 Sotopia 的数据集和评估器
"""

import os
import asyncio
import logging

# 尝试加载环境变量（如果安装了 python-dotenv）
try:
    from dotenv import load_dotenv
    load_dotenv("api.env")
except ImportError:
    # 如果没有安装 dotenv，直接从环境变量读取
    pass

try:
    from rich.logging import RichHandler
    use_rich = True
except ImportError:
    use_rich = False

# 配置 Gemini API Key（供 litellm 使用）
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-pro")

if GEMINI_API_KEY:
    os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
    print(f"✓ Gemini API Key 已配置")
    print(f"✓ 使用模型: {GEMINI_MODEL_NAME}")
else:
    print("⚠ 警告: 未找到 GEMINI_API_KEY，请检查 api.env 文件")

# 导入 Sotopia 相关模块
from sotopia.samplers import UniformSampler
from sotopia.server import arun_one_episode
from sotopia.agents.llm_agent import LLMAgent
from sotopia.envs.parallel import ParallelSotopiaEnv
from sotopia.envs.evaluators import (
    RuleBasedTerminatedEvaluator,
    EpisodeLLMEvaluator,
    EvaluationForTwoAgents,  # 旧版本使用这个
    SotopiaDimensions,  # 旧版本从这里导入
)

# 为了兼容性，将 EvaluationForTwoAgents 重命名为 EvaluationForAgents
# 这样代码的其他部分不需要修改
EvaluationForAgents = EvaluationForTwoAgents

# 配置日志
FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
if use_rich:
    logging.basicConfig(
        level=logging.INFO,
        format=FORMAT,
        datefmt="[%X]",
        handlers=[RichHandler()],
    )
else:
    logging.basicConfig(
        level=logging.INFO,
        format=FORMAT,
        datefmt="[%X]",
    )
logger = logging.getLogger(__name__)


async def run_sotopia_with_gemini():
    """
    使用 Gemini 模型运行 Sotopia 模拟，并使用 Sotopia 的评估器
    """
    # 配置模型名称（litellm 格式）
    # 对于 Gemini，litellm 使用格式: gemini/gemini-2.5-pro
    gemini_model_name = f"gemini/{GEMINI_MODEL_NAME}"
    
    logger.info(f"使用模型: {gemini_model_name}")
    
    # 创建采样器来从 Sotopia 数据集采样
    sampler = UniformSampler()
    
    # 配置环境参数，包括评估器
    env_params = {
        "model_name": gemini_model_name,  # 环境使用 Gemini
        "action_order": "round-robin",
        "evaluators": [
            RuleBasedTerminatedEvaluator(max_turn_number=20, max_stale_turn=2),
        ],
        "terminal_evaluators": [
            EpisodeLLMEvaluator(
                gemini_model_name,  # 评估器也使用 Gemini
                EvaluationForAgents[SotopiaDimensions],  # 使用 Sotopia 的评估维度
            ),
        ],
    }
    
    # 从数据集采样一个环境-智能体组合
    logger.info("正在从 Sotopia 数据集采样...")
    env_agent_combo_iter = sampler.sample(
        agent_classes=[LLMAgent, LLMAgent],  # 两个智能体
        n_agent=2,
        env_params=env_params,
        agents_params=[
            {"model_name": gemini_model_name},  # 智能体1使用 Gemini
            {"model_name": gemini_model_name},  # 智能体2使用 Gemini
        ],
        size=1,  # 只运行一个 episode
    )
    
    # 获取第一个采样结果
    env, agents = next(env_agent_combo_iter)
    
    logger.info(f"环境场景: {env.profile.scenario}")
    logger.info(f"智能体1: {agents[0].agent_name} (目标: {env.profile.agent_goals[0]})")
    logger.info(f"智能体2: {agents[1].agent_name} (目标: {env.profile.agent_goals[1]})")
    
    # 运行一个 episode（使用 streaming 模式以获取评估结果）
    logger.info("开始运行 episode...")
    episode_generator = await arun_one_episode(
        env=env,
        agent_list=agents,
        omniscient=False,
        script_like=False,
        tag="agentscope-gemini",
        push_to_db=False,  # 设置为 True 可以保存到数据库
        streaming=True,  # 使用 streaming 模式以获取评估结果
    )
    
    # 收集所有消息和评估结果
    all_messages = []
    evaluation_rewards = None
    evaluation_reasoning = None
    
    async for messages in episode_generator:
        all_messages = messages
        # 检查是否有评估结果（评估结果在最后两个 turn 中）
        if messages and len(messages) >= 2:
            # 检查倒数第二个 turn（Rewards）
            if len(messages) >= 2:
                rewards_turn = messages[-2]
                if rewards_turn and len(rewards_turn) > 0:
                    first_msg = rewards_turn[0]
                    if isinstance(first_msg, tuple) and len(first_msg) >= 3:
                        speaker, recipient, message = first_msg[0], first_msg[1], first_msg[2]
                        if speaker == "Evaluation" and recipient == "Rewards":
                            try:
                                rewards_str = message.to_natural_language()
                                evaluation_rewards = eval(rewards_str)
                            except Exception as e:
                                logger.warning(f"无法解析评估分数: {e}")
                                evaluation_rewards = message.to_natural_language()
            
            # 检查最后一个 turn（Reasoning）
            reasoning_turn = messages[-1]
            if reasoning_turn and len(reasoning_turn) > 0:
                first_msg = reasoning_turn[0]
                if isinstance(first_msg, tuple) and len(first_msg) >= 3:
                    speaker, recipient, message = first_msg[0], first_msg[1], first_msg[2]
                    if speaker == "Evaluation" and recipient == "Reasoning":
                        evaluation_reasoning = message.to_natural_language()
    
    # 打印对话历史（排除评估消息）
    logger.info("\n" + "="*80)
    logger.info("对话历史:")
    logger.info("="*80)
    for turn_messages in all_messages:
        for speaker, recipient, message in turn_messages:
            if speaker == "Evaluation":
                continue  # 跳过评估消息，稍后单独显示
            if speaker == "Environment":
                logger.info(f"\n[Environment] {message.to_natural_language()}")
            else:
                logger.info(f"\n[{speaker}] {message.to_natural_language()}")
    
    # 显示评估结果
    logger.info("\n" + "="*80)
    logger.info("评估结果:")
    logger.info("="*80)
    
    if evaluation_rewards is not None:
        logger.info(f"\n智能体评分:")
        for i, reward in enumerate(evaluation_rewards):
            if isinstance(reward, (list, tuple)) and len(reward) >= 2:
                overall_score = reward[0]
                details = reward[1]
                logger.info(f"  智能体 {i+1} - 总体评分: {overall_score}")
                if isinstance(details, dict):
                    for dimension, score in details.items():
                        if dimension != "overall_score":
                            logger.info(f"    - {dimension}: {score}")
            else:
                logger.info(f"  智能体 {i+1} - 评分: {reward}")
    
    if evaluation_reasoning:
        logger.info(f"\n评估推理:")
        logger.info(f"  {evaluation_reasoning}")
    
    return all_messages


async def main():
    """主函数"""
    try:
        await run_sotopia_with_gemini()
        logger.info("\n✓ Episode 运行完成!")
    except Exception as e:
        logger.error(f"\n✗ 运行出错: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    asyncio.run(main())

