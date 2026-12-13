# RAG知识点

## 三步核心流程

**第一步：把文档处理成可检索的向量库**

》》》文档加载：读取pdf，word，HTML，txt等原始资料

》》》过滤清洗文本：过滤如页眉，页码等无用的东西，清洗如标点符号等东西

》》》文本切分（chunk）：把长文本拆成小块，避免上下文过长

》》》向量化（embedding）：用模型把文本块转成向量

》》》存入向量数据库：向量+原文一起保存，建立索引

**第二步：索引**

用户提问后，找到相关资料

》》》用户问题做向量化

》》》拿问题向量去向量库做相似度匹配

》》》召回最相关的若干文本片段（Top-K）

**第三步：增强生成**

把检索到的内容交给大模型回答

》》》拼接 Prompt：系统提示 + 检索到的资料 + 用户问题

》》》大模型基于给定资料生成答案

》》》输出回答，尽量依据检索内容，减少幻觉

## 依赖包需求

```python
pip install pymupdf==1.25.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

```python
from langchain_community.document_loaders import PyPDFLoader
```

```python
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
```

```python
pip install unstructured==0.17.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## **加载**

```python
pdf_loader = PyPDFLoader("/teacher_data/wtb/教学文档/大模型教学文档/large_model/bigmodel/RAG/car_info.pdf")
documents = pdf_loader.load()
print(type(documents))  #list
print(type(documents[0]))  #Document
```

```python
filepath="/teacher_data/wtb/教学文档/大模型教学文档/large_model/bigmodel/data/峨眉山讲解词.docx"
doc_loader = UnstructuredWordDocumentLoader(file_path=filepath,mode="elements")
documents = doc_loader.load()
print(type(documents))  #list
print(len(documents))
print(type(documents[0]))  #Document
print(documents[0])

```

## **过滤**

```python
SKIP_CATEGORIES = {"Header", "Footer", "PageNumber"}

filtered = [
    doc for doc in documents
    if doc.metadata.get("category") not in SKIP_CATEGORIES
]
```

```python
'''
模式	粒度	适用场景
single	整个文档	文档较短，需整体处理
elements	段落/标题/列表等元素	需要精细结构化解析，保留语义边界
paged	按页	需要按页面区分内容

使用 elements 模式时，每个 Document 的 metadata 会包含额外信息：
{
    "source": "xxx.docx",
    "category": "Title",        # 元素类型
    "element_id": "abc123",     # 元素唯一ID
    "filename": "xxx.docx",
    "page_number": 1,
    ...
}

category 常见值包括：Title、NarrativeText、ListItem、Table、Header、Footer 等。
需要对category进行过滤
'''


```

## 清洗

不同类型的文档  需要清洗的内容不同 没有标准的范式

采用正则表达式 清洗一些内容

```python
def clean_pdf_text(text: str) -> str:
    _SECTION_HEADERS = "提示信息|警告！|注意！|说明！|帮助信息|图标和插图说明"
    """清洗 PDF 提取文本中的排版折行，保留段落/标题结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 合并汉字之间的排版折行（如 造\n成、版\n本）
    text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)

    # 合并标点后的折行（如 部位，\n其他）
    text = re.sub(r"(?<=[，。；：！？、）」』])\n(?=[\u4e00-\u9fff])", "", text)

    # 在常见标题词后恢复换行，避免「提示信息警告！」粘在一起
    text = re.sub(rf"({_SECTION_HEADERS})(?=[\u4e00-\u9fff])", r"\1\n", text)

    # 多个空行压成段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
```

```python
import jionlp as jio


# #例1
# text = "请拨打电话13800138000，或400-123-4567"

# jio.clean_text(text)           # 一键清洗：HTML、URL、邮箱、电话、异常字符
# jio.remove_phone_number(text)  # 只删电话
# jio.remove_email(text)         # 只删邮箱
# jio.remove_url(text)           # 只删 URL
# jio.split_sentence(text)       # 中文分句（做 chunk 很有用）

# print(jio.clean_text(text))

```

```python
from langchain_core.documents import Document

clead_documents = []

for doc in documents:
    cleaned_content = clean_pdf_text(jio.clean_text(doc.page_content))

    cleaned_doc = Document(
        page_content=cleaned_content,
        metadata=doc.metadata
    )
    clead_documents.append(cleaned_doc)



print(clead_documents[:1])

```

## milvus

```python
# pip install pymilvus

# pip install langchain_milvus


# from pymilvus import MilvusClient

# client = MilvusClient(uri="http://192.168.2.197:19530")

# print(client.get_server_version())

# client.close()


#做向量数据库   存储向量数据
```

```python
from langchain_milvus import Milvus
from langchain_community.document_loaders import UnstructuredWordDocumentLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import re 

import jionlp as jio

from langchain_core.documents import Document


from langchain_ollama import OllamaEmbeddings

loader = UnstructuredWordDocumentLoader("/teacher_data/wtb/教学文档/大模型教学文档/large_model/bigmodel/data/峨眉山讲解词.docx",mode="paged")
data = loader.load()



cleaned_documents = []
for doc in data:
    cleaned_content = jio.clean_text(doc.page_content)
    cleaned_documents.append(Document(
        page_content=cleaned_content,
        metadata=doc.metadata
    ))


text_splitter = RecursiveCharacterTextSplitter(
    # 设置分隔符，这里使用 ".!?" 来匹配句子结束符号
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
    # 设置每个片段的最大长度 chunk_size 一般根据文档内容或大小来设置,
    chunk_size=500,
    # 设置每个片段之间的重叠字符数量   chunk_overlap = chunk_size * 10% 或 15%
    chunk_overlap=75,
    # 设置是否长内容优先
    length_function=len
)

split_docs = text_splitter.split_documents(cleaned_documents[:5])


embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://192.168.1.105:11434")


vector= Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    connection_args={
        "uri": "http://192.168.2.197:19530"
    },
    collection_name="travel_knowledge_base",
    enable_dynamic_field=True

)

print("向量数据库创建成功！")

```

**检索向量数据库的内容**

```python
import os
from dotenv import load_dotenv
load_dotenv("/teacher_data/wtb/教学文档/大模型教学文档/.env")
from langchain_milvus import Milvus

from langchain_ollama import OllamaEmbeddings

from langchain.tools import tool

from langchain_core.tools.retriever import create_retriever_tool

from langchain_openai import ChatOpenAI


from langchain.agents import create_agent
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://192.168.1.105:11434")

llm = ChatOpenAI(model="deepseek-flash",api_key=os.getenv("API_KEY"),base_url="https://api.deepseek.com")


vector = Milvus(
    embedding_function=embeddings,
    connection_args={
        "uri": "http://192.168.2.197:19530"
    },
    collection_name="travel_knowledge_base"

)


retriever = vector.as_retriever(search_kwargs={"k": 2})


res = retriever.invoke("峨眉山有哪些景点？")


retriever_tool = create_retriever_tool(
    retriever,
    name="travel_knowledge_base",
    description="当你搜索旅游相关的知识的时候你就可以调用该工具查询旅游知识库"
)


agnent = create_agent(
    tools=[retriever_tool],
    model=llm,
)


res = agnent.invoke({"messages": [("user", "峨眉山有哪些景点？")]})

print(res)

```

## jieba

```python
from langchain_community.retrievers import BM25Retriever

from langchain_community.document_loaders import PyMuPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import jieba

loader = PyMuPDFLoader("/teacher_data/wtb/教学文档/大模型教学文档/large_model/bigmodel/data/car_info.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
chunks = text_splitter.split_documents(documents)


#定一个一个分词函数，用于分词
def chinese_tokenizer(text: str):
    return [word for word in jieba.cut(text) if word.strip()]



bm25_retriever = BM25Retriever.from_documents(chunks,preprocess_func=chinese_tokenizer)

res = bm25_retriever.invoke("汽车车顶行李架最大载荷是多少？")
print(res)


```

```python
from langchain_milvus import Milvus,BM25BuiltInFunction
from langchain_ollama import OllamaEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter


from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.embeddings import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://192.168.1.105:11434")


loader = PyMuPDFLoader(r"/teacher_data/wtb/教学文档/大模型教学文档/large_model/bigmodel/data/car_info.pdf")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)

chunks = text_splitter.split_documents(documents)


vectorstore = Milvus.from_documents(
    documents=chunks,
    embedding=embeddings,
    builtin_function=BM25BuiltInFunction(
        analyzer_params={"type": "chinese"}
    ),
    vector_field=["dense", "sparse"],
    connection_args={
        "uri": "http://192.168.1.105:19530"
    },
    collection_name="car_info",
    drop_old=False,
    )




```

