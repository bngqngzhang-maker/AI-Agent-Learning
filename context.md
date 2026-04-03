## context

context：模型的输入

### 三大问题

1、大多数模型的context window 非常有限

2、输入太杂乱会影响模型理解

3、输入越多，成本越高

context window：模型输入的上限，比如gemini2.5 pro是100万token

## context engineering（上下文工程）

目标：精心设计给模型的输入内容

contextx engineering流行原因：1、模型足够强大2、agent兴起

![image-20260402233323176](C:\Users\50756\AppData\Roaming\Typora\typora-user-images\image-20260402233323176.png)

### context engineering的四大实现角度

1、保存context：总结context并保存至llm的记忆库（硬盘、内容）

2、选择context：分为静态和动态。

静态选择：所有内容都放入context；动态选择：选择和用户最相关的，比如rag

3、压缩context：可以指定压缩方案，将context总结压缩

4、隔离context：不同agent之间的context是相互隔离的