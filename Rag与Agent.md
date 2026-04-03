学习链接：[RAG开发-07、LangChain模型的流式输出_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1yjz5BLEoY?spm_id_from=333.788.player.switch&vd_source=c177fd8d8bf3bfccd98cfe15f4cb80eb&p=23)

# Ollama本地部署

1、下载

![image-20260324151729784](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260324151729784.png)

2、安装

3、调用

更改base_url与model

# open ai 使用

openai库是OpenAi公司发布的。

使用主要有3个流程

1. 创建客户端对象（OpenAI类对象）
2. 和模型对话（client.chat.completions.create）,可以提供3个角色使用：system设定模型的行为和规则；assistant设定模型的回答，由用户设定；user处理用户的提问
3. 处理结果：response.choice[0].message.content

# 提示词过程

1、提示词工程（Prompt Engineering）,不更新模型权重的情况下如何与大模型交互以引导其行为，从而获得所需要结果的方法。

2、借鉴模型训练的方法Zero-shot和Few-shot。zero-shot零样本，给予模型训练阶段学习的属性或语义关联，去迁移到未知的新类别。少样本：基于少量样本，快速泛化识别新样本。

3、提示词优化层面。zero-shot：无提示，语言描述任务，依赖预训练模型知识回答。few-shot：给模型少量提示，引导模型对齐示例输出结果。

# Langchain

## langchain基础：![](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260324161601071.png)

# RAG

## 1、简介：

![image-20260324162549165](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260324162549165.png)

RAG就是在向模型提问问题之前基于已有的知识库或文档做检索，确保向模型提问的内容更紧缺以及包含足够的信息量用以提供给模型。

RAG的核心价值：解决知识时效性问题、降低大模型幻觉、无需重新训练模型

## 2、向量

向量就是文本的数学身份证，他把一段文字的语义信息转换成一串固定长度的数组列表，让计算机看懂文字的含义并做相似度计算。

向量的文本嵌入过程，可以借助文本嵌入模型实现，如text-embedding-v1
向量的匹配通过算法实现，如余弦相似度

向量的唯独表示一段文本在多少个抽象语义特征方面的强度

维度数代表模型用多少个抽象语义特征来描述文本

唯独越多，做语义匹配越精准，但性能压力也会随之增大
![image-20260324163931760](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260324163931760.png)

余弦相似度：向量的点积/向量的模长

```python
def get_dot(vec_a,vec_b):
    if len(vec_a)!= len(vec_b):
        raise ValueError("2个向量必需维度相同")
       dot_sum = 0
    for a,b in zip(vec_a,vec_b):
        dot_sum += a*b
    return dot_sum

def get_norm(vec):
    sum_squre = 0
    for v in vec:
        sum-squre += v*v
    return np.sqrt(sum_squre)

def cosine_similarity(vec_a,vec_b):
    return get_dot(vec_a,vec_b)/(get_norm(vec_a)*get_norm(vec_b))
```

## langchain 调用llm

有连个方法调用模型：

invoke，一次性返回完整结果

stream，逐段流式输出

```python
# langchain_tongyi.py
from dotenv import load_dotenv
from langchain_community.llms import Tongyi

load_dotenv()  # 👈 关键！加载 .env 文件

model = Tongyi(model="qwen-max")
question = input("""请输入问题：""")

# response = model.invoke(question)#一次性返回所有结果
# print(response)
response = model.stream(question)#逐行返回结果
for chunk in response:
    print(chunk,end="",flush=True)#flush=True 保证输出

```

## langchain调用聊天模型

![image-20260324225247074](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260324225247074.png)

## langchain提示词模板

1、PromptTemplate

```python
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Tongyi
from dotenv import load_dotenv
load_dotenv()
prompt_template = PromptTemplate.from_template(
    "简单回答我的问题，尽量20get字以内: {question}"
)
# prompt_text = prompt_template.format(question="如何使用 LangChain？")
# model = Tongyi(model="qwen-max")

# res = model.invoke(prompt_text)
# print(res)

model = Tongyi(model="qwen-max")
chain = prompt_template | model

res = chain.invoke({"question": "如何使用 LangChain？"})
print(res)
```

2、FewShotPromptTemplate

```python
from langchain_core.prompts import FewShotPromptTemplate,PromptTemplate
from langchain_community.llms import Tongyi
from dotenv import load_dotenv
load_dotenv()
example_prompt = PromptTemplate.from_template("单词：{word},反义词：{antonym}")

example_data = [
    {"word":"中国", "antonym":"外国"},
    {"word":"大","antonym":"小"}
]
# FewshotPromptTemplate(
#     example_prompt=None, #示例数据的模板
#     examples = None,#示例的数据（用来注入动态数组的），list内嵌字典
#     prefix=None,#示例之前的描述
#     suffix=None,#示例之后的描述
#     input_variables=[],#输入变量,列表
# )
few_shot_template = FewShotPromptTemplate(
    example_prompt=example_prompt,#示例数据的模板
    examples = example_data,#示例的数据（用来注入动态数组的），list内嵌字典
    prefix="输入一个单词，输出它的反义词。示例如下：",
    suffix="基于前面的示例告诉我，{input_word}的反义词是？",
    input_variables=["input_word"]#输入变量,
)
model = Tongyi(model="qwen-max")
prompt_text = few_shot_template.format(input_word=input("请输入一个单词："))
print(model.invoke(prompt_text))
```

3、ChatPromptTemplate

```python
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_models import ChatTongyi
from dotenv import load_dotenv
load_dotenv()
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system","你是一个诗人"),
        MessagesPlaceholder("history"),
        ("human","请写一首关于{topic}的诗")
    ]
)
history_data = [
    ("human","请写一首关于不想学习的诗"),
    ('ai',"哦，那我给你写一首关于不想学习的诗吧"),
]

prompt_text = chat_prompt.invoke({"topic":"找实习很累，不想学了","history":history_data})
print(prompt_text)
model = ChatTongyi(model="qwen3-max")
res  = model.invoke(prompt_text)
print(res.content)
```

## chain

chain将组件串联，上一个组件的输出作为下一个组件的输入，时langchain链的核心工作原理，也是链式调用的核心价值：实现数据的自动化流转与组件的协同工作，如下：

chain = prompt_template| model

前提：Runnable子类对象才能入链（callable,mapping接口子类对象也可加入)，目前学习到的组件，有如下继承关系：
![image-20260330220735514](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260330220735514.png)

通过invoke或stream进行阻塞执行或流式执行：

![image-20260330220353221](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260330220353221.png)

```python
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_models import ChatTongyi
from dotenv import load_dotenv
load_dotenv()
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system","你是一个诗人"),
        MessagesPlaceholder("history"),
        ("human","请写一首关于{topic}的诗")
    ]
)
history_data = [
    ("human","请写一首关于不想学习的诗"),
    ('ai',"哦，那我给你写一首关于不想学习的诗吧"),
]
model = ChatTongyi(model="qwen3-max")

#组成链，要求：每个组件都是runnable的子类实现
chain = chat_prompt | model

res = chain.invoke({"topic":"找实习很累，不想学了","history":history_data})

print(res.content)
```

