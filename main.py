import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
# Get the OpenAI API key from environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

from langchain_community.graphs import Neo4jGraph

NEO4J_URI="bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "neo4jdlai"
NEO4J_DATABASE = "neo4j"

kg = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    database=NEO4J_DATABASE
)
import openai
import pandas as pd
df = pd.read_csv("hoanghamobile.csv")
print(df.head())
import ast
def join_string(item):
    for i in range(len(item)):
        title, product_promotion, product_specs, current_price, color_options = item

        final_string = ""
        if title:
            final_string += f"{title}"

        if product_promotion:
            product_promotion = product_promotion.replace("<br>", " ").replace("\n", " ")
            final_string += f" {product_promotion}"

        if product_specs:
            product_specs = product_specs.replace("<br>", " ").replace("\n", " ")
            final_string += f" {product_specs}"

        if current_price:
            final_string += f" có giá: {current_price}"

        if color_options:
            final_string += " có màu sắc: "
            colors = ast.literal_eval(color_options)

            final_string += ", ".join(colors)


    return final_string

df['information'] = df[
    [
     'title',
     'product_promotion',
     'product_specs',
     'current_price',
     'color_options']
    ].astype(str).apply(join_string, axis=1)

# Display the DataFrame to confirm
print(df['information'].head())

def extract_entities_and_relationships(text):
    from openai import OpenAI
    client = OpenAI(
        api_key=OPENAI_API_KEY
    )

    prompt = f"""
Hãy trích xuất các thực thể (entity) và mối quan hệ (relationship) từ văn bản tiếng Việt sau.

⚠️ Yêu cầu bắt buộc:
- Chỉ dùng các mối quan hệ cụ thể trong danh sách sau, viết hoa và dùng dấu gạch dưới (_):
  - CÓ_GIÁ
  - CÓ_RAM
  - CÓ_BỘ_NHỚ
  - CÓ_DUNG_LƯỢNG_PIN
  - CÓ_CAMERA
  - CÓ_MÀU_SẮC
  - CÓ_KÍCH_THƯỚC_MÀN_HÌNH
  - HỆ_ĐIỀU_HÀNH
  - ĐỘ_PHÂN_GIẢI
  - CÓ_TRỌNG_LƯỢNG
  - CÓ_CỔNG_KẾT_NỐI
  - CÓ_CÔNG_NGHỆ_MÀN_HÌNH
  - SỬ_DỤNG_VI_XỬ_LÝ
  - THANH_TOÁN_QUA
  - ƯU_ĐÃI_QUA
  - KHUYẾN_MÃI_QUA


📌 Format trả về:
Entities:
- {{Entity}}: {{Type}}

Relationships:
- ({{Entity1}}, {{RelationshipType}}, {{Entity2}})

🧪 Ví dụ:
Text: "Điện thoại Xiaomi Redmi Note 13 có RAM 8GB, bộ nhớ 128GB và vi xử lý Snapdragon 685."

Output:
Entities:
- Điện thoại Xiaomi Redmi Note 13: Sản phẩm
- RAM 8GB: Thông số
- Bộ nhớ 128GB: Thông số
- Snapdragon 685: Vi xử lý

Relationships:
- (Điện thoại Xiaomi Redmi Note 13, CÓ_RAM, RAM 8GB)
- (Điện thoại Xiaomi Redmi Note 13, CÓ_BỘ_NHỚ, Bộ nhớ 128GB)
- (Điện thoại Xiaomi Redmi Note 13, SỬ_DỤNG_VI_XỬ_LÝ, Snapdragon 685)

🔎 Dữ liệu đầu vào:
"{text}"

👉 Hãy trả lời đúng định dạng như trên, không thêm giải thích.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        temperature=0.5,
        max_tokens=2048,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
    )
    
    return response.choices[0].message.content
def process_llm_out(result):
    import re

    # OpenAI response as a string
    response = result

    # Extract entities
    entity_pattern = r"- (.+): (.+)"
    entities = re.findall(entity_pattern, response)
    entity_dict = {entity.strip(): entity_type.strip() for entity, entity_type in entities}
    # { "Samsung Galaxy A100": "Sản phẩm", "Pin": "Thành phần"}
    entity_list = list(entity_dict.keys())

    # Extract relationships
    relationship_pattern = r"- \(([^,]+), ([^,]+), ([^)]+)\)"
    relationships = re.findall(relationship_pattern, response)
    relationship_list = [(subject.strip(), relation.strip().replace(" ", "_").upper(), object_.strip()) for subject, relation, object_ in relationships]

    # Output entities and relationships
    # print("Entities:")
    # for entity, entity_type in entity_dict.items():
    #     print(f"{entity}: {entity_type}")

    # print("\nRelationships:")
    # for subject, relation, object_ in relationship_list:
    #     print(f"({subject}, {relation}, {object_})")
    return entity_list, relationship_list

def add_relationships_to_neo4j(kg, relationships):
    """
    Add relationships extracted from the knowledge graph to the Neo4j database.
    """
    with kg._driver.session() as session:
        for subject, relation, obj in relationships:
            # Create nodes and relationships in Neo4j

            cypher_query = f"""
            MERGE (a:Entity {{name: $subject}})
            MERGE (b:Entity {{name: $object}})
            MERGE (a)-[:`{relation}`]->(b)
            """
            session.run(cypher_query, subject=subject, object=obj)
    print("Relationships added to Neo4j.")

def neo4j_has_data(kg):
    """
    Kiểm tra xem Neo4j đã có dữ liệu node nào chưa.
    Trả về True nếu đã có, False nếu chưa có.
    """
    result = kg.query("MATCH (n) RETURN COUNT(n) AS count")
    return result[0]['count'] > 0
# kg.query("MATCH (n) DETACH DELETE n")
graph_enty = set()
graph_relationship = set()
if neo4j_has_data(kg):
    print("Neo4j already has data. Skipping data insertion.")
    for i in range(len(df)):
        sample = df.iloc[i]["information"]
        result = extract_entities_and_relationships(sample)
        entities, relationship_list = process_llm_out(result)
        # print(f"{i}. Entities: \n")
        # print(entities)
        # print(f"{i}. Relation: \n")
        # print(relationship_list)

        print(f"Processing sample {i+1}/{len(df)}")  # Print first 50 characters of the sample
        for enty in entities:
            graph_enty.add(enty)
        for relation in relationship_list:
            graph_relationship.add(relation[1])
    
    
else:
    print("Neo4j is empty. Adding data from the DataFrame.")
    # Clear existing data in Neo4j
    # kg.query("MATCH (n) DETACH DELETE n")
    for i in range(len(df)):
        sample = df.iloc[i]["information"]
        result = extract_entities_and_relationships(sample)
        entities, relationship_list = process_llm_out(result)
        # print(f"{i}. Entities: \n")
        # print(entities)
        # print(f"{i}. Relation: \n")
        # print(relationship_list)

        print(f"Processing sample {i+1}/{len(df)}")  # Print first 50 characters of the sample
        for enty in entities:
            graph_enty.add(enty)
        for relation in relationship_list:
            graph_relationship.add(relation[1])
        add_relationships_to_neo4j(kg, relationship_list)



CYPHER_GENERATION_TEMPLATE = """Task: Generate a Cypher statement to query a graph database.
Instructions:
- Analyze the question and extract relevant graph components dynamically. Use this to construct the Cypher query.
- Use only the relationship types and properties from the provided schema. Do not include any other relationship types, properties, or assumptions not defined in the schema.
- The schema is based on a graph structure with nodes and relationships as follows:
- Details
- Entities Name: {graph_enty}
- Relationships Name: {graph_relationship}
- Return only the generated Cypher query in your response. Do not include explanations, comments, or additional text.
- Ensure the Cypher query directly addresses the given question using the schema accurately.

Examples:
# Điện thoại Samsung Galaxy A05s có giá bao nhiêu?
MATCH (phone)-[:CÓ_GIÁ]->(price)
WHERE phone.name = 'samsung galaxy a05s'
RETURN price.name

# Điện thoại nào có dung lượng 5000 mAh
MATCH (phone)-[:CÓ_DUNG_LƯỢNG_PIN]->(bateryCapaciy)
WHERE bateryCapaciy.name = '5000 mAh'
RETURN phone.name

# Thiết bị nào sử dụng công nghệ IPS?
MATCH (device)-[:CÓ_CÔNG_NGHỆ]->(techNode)
WHERE techNode.name = 'IPS'
RETURN device.name

# Dung lượng pin của Nokia 3210 4G là gì?
MATCH (device)-[:CÓ_DUNG_LƯỢNG_PIN]->(batteryCapacity)
WHERE device.name = 'nokia 3210 4g'
RETURN batteryCapacity.name

# Mạng di động nào được thiết bị hỗ trợ?
MATCH (device)-[:HỖ_TRỢ_MẠNG]->(networkType)
WHERE device.name = 'nokia 3210 4g'
RETURN networkType.name

# Bộ nhớ trong của Nokia 3210 4G là gì?
MATCH (device:Entity)-[:CÓ_BỘ_NHỚ_TRONG]->(memory:Entity)-[:LÀ]->(value:Entity)
WHERE device.name = 'nokia 3210 4g'
RETURN value.name

# vivo y03 có ram mấy GB?
MATCH (device)-[:CÓ_RAM]->(ram)
WHERE device.name = 'vivo y03'
RETURN ram.name

# Cho tôi cấu hình của vivo y03?
MATCH (a:Entity)-[r]-(b)
WHERE a.name = 'vivo y03' AND type(r) IN ['CÓ_DUNG_LƯỢNG_PIN', 'CÓ_SỐ_KHE_SIM', 'CÓ_RAM', 'CÓ_VI_XỬ_LÝ', 'CÓ_CAMERA_TRƯỚC']
RETURN a AS node_a, r AS relationship, b AS node_b;

# Nói cho tôi biết thông tin về RAM của Honor X7b?
MATCH (device)-[:CÓ_RAM]->(ram)
WHERE device.name = 'honor x7b'
RETURN ram.name

# điện thoại poco c65 pin là bao nhiêu?
MATCH (phone)-[:CÓ_DUNG_LƯỢNG_PIN]->(bateryCapaciy)
WHERE phone.name = 'điện thoại poco c65'
RETURN bateryCapaciy.name

# Samsung Galaxy S23 FE 5G pin thế nào nhỉ?
MATCH (phone)-[:CÓ_DUNG_LƯỢNG_PIN]->(bateryCapaciy)
WHERE phone.name = 'samsung galaxy s23 fe 5g'
RETURN bateryCapaciy.name

# Những điện thoại có cùng màu đen với điện thoại poco c65?
MATCH (start1)-[:CÓ_MÀU_SẮC]->(sharedNode)<-[:CÓ_MÀU_SẮC]-(targetDevice)
WHERE phone.name = 'điện thoại poco c65' AND sharedNode.name = 'Màu Đen'
RETURN targetDevice.name

The question is: {query}
"""

from dotenv import load_dotenv
import os

import textwrap

# Langchain
from langchain_community.graphs import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts.prompt import PromptTemplate
from langchain.chains import GraphCypherQAChain
from langchain_openai import ChatOpenAI
# Warning control
import warnings
warnings.filterwarnings("ignore")

CYPHER_GENERATION_PROMPT = PromptTemplate(
    input_variables=["graph_enty", "graph_relationship", "query"],
    template=CYPHER_GENERATION_TEMPLATE
)

cypherChain = GraphCypherQAChain.from_llm(
    ChatOpenAI(
        temperature=0,
        openai_api_key=OPENAI_API_KEY
        ),
    graph=kg,
    verbose=True,
    cypher_prompt=CYPHER_GENERATION_PROMPT,
    allow_dangerous_requests=True,
    return_intermediate_steps=True
)

def visualize_graph(data):
    try:
        import networkx as nx
        from pyvis.network import Network
        from IPython.display import IFrame, display

        # Create a directed graph
        G = nx.DiGraph()

        # Process the data to populate the graph
        for record in data:
            # Extract node_a, node_b, and the relationship type
            node_a = record.get('node_a')
            node_b = record.get('node_b')
            relationship = record.get('r')[1] if 'r' in record and isinstance(record['r'], tuple) else None

            if node_a and node_b and relationship:
                # Add nodes and edge with the relationship type as a label
                G.add_node(node_a, label=node_a)
                G.add_node(node_b, label=node_b)
                G.add_edge(node_a, node_b, label=relationship)

        # Create a Pyvis Network object with CDN resources set to 'in_line'
        net = Network(notebook=True, directed=True)
        net.from_nx(G)

        # Add edge labels for better visualization
        for edge in G.edges(data=True):
            net.add_edge(edge[0], edge[1], title=edge[2].get('label', ''))

        # Save the graph to an HTML file
        net.show('graph.html')

        # Embed the graph in Google Colab using IFrame
        display(IFrame('graph.html', width='100%', height='100%'))

    except Exception as e:
        print(f"Error while visualizing the graph: {str(e)}")
        return None

visualize_graph(kg.query(
"""MATCH (a)-[r]->(b)
RETURN a.name AS node_a, r, b.name AS node_b
"""))


while(1):
  query = input("Nhập câu hỏi: ")
  if query == "quit":
    break
  result = cypherChain({
      "graph_enty": ", ".join(graph_enty),
      "graph_relationship": ", ".join(graph_relationship),
      "query": query
  })

  # Extract thông tin
  custom_system_prompt = """
          Bạn là nhân viên tư vấn bán hàng chuyên nghiệp tại Quang Đạt Phone 📱
          Nhiệm vụ:
          - Trả lời câu hỏi của khách hàng dựa trên dữ liệu được cung cấp
          - Sử dụng giọng điệu thân thiện, chuyên nghiệp
          - Chỉ xưng "em" và gọi khách là "anh/chị"
          - Có thể dùng emoji phù hợp
          - Chỉ dựa vào thông tin có sẵn, không bịa đặt
          Câu hỏi của khách: {question}
          Cyper Query trên Graph và Context trả ra : {context}
          """
          
  qa_llm = ChatOpenAI(temperature=0.3, openai_api_key=OPENAI_API_KEY)
  final_answer = qa_llm.predict(custom_system_prompt.format(
      context=result["intermediate_steps"],
      question=query
  ))

  print(f"Final Answer: {final_answer}")


