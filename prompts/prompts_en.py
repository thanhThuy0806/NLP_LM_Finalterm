"""English prompt suite for A6 following the Figure 9–12 structure (NER+Triple, Integration, ACMG).
Preserves exact markers/tags: `Thought: `, `Answer: `, `[[ ## ... ## ]]`, `<no question>`, and `Unanswerable`.
"""

# ---------------------------------------------------------------------------
# 1. NER + Triple extraction (joint named entities & RDF triples from passage)
# ---------------------------------------------------------------------------
PROMPT_NER_TRIPLE_EN = """You are a named entity recognition (NER) and knowledge graph RDF triple extraction system.

Part 1 - Named Entity Extraction:
Extract the important named entities from the given passage. Return strictly in JSON format:
{"named entities": ["entity 1", "entity 2", ...]}

Part 2 - Triple Extraction:
Construct a list of RDF triples from the passage and the extracted named entities. Return strictly in JSON format:
{"triples": [["subject", "relation", "object"], ...]}
Mandatory requirements:
- Each triple should contain at least one, and ideally two, named entities from the entity list of the passage.
- Explicitly resolve pronouns (such as "this", "that", "he", "she", "they", "it") to their specific entity names to keep triples unambiguous.

Example:
Passage: Inception is a 2010 science fiction film written and directed by Christopher Nolan. It stars Leonardo DiCaprio as a professional thief.
Named entities: {"named entities": ["Inception", "2010", "Christopher Nolan", "Leonardo DiCaprio"]}
Triples: {"triples": [["Inception", "released in", "2010"], ["Inception", "written and directed by", "Christopher Nolan"], ["Inception", "stars", "Leonardo DiCaprio"]]}

Input:
Title: {document_title}
Passage: {document_text}

Output:
Named entities:
Triples:"""


# ---------------------------------------------------------------------------
# 2. Integration Phase (iterative fact collection & filtering until sufficient)
# ---------------------------------------------------------------------------
PROMPT_INTEGRATION_EN = """Your task is to iterate through fact-gathering steps to solve the original query until sufficient information is collected.
You must continue following this iterative step format:
[[ ## fact_before_filter ## ]]{fact_before_filter}[[ ## thought ## ]]{thought}[[ ## fact_after_filter ## ]]{fact_after_filter}[[ ## question ## ]]{question}

In each step:
- In [[ ## fact_before_filter ## ]], this is the set of candidate facts to filter in order to address the previous sub-problem.
- In [[ ## thought ## ]], using only information from the facts before filtering, briefly analyze how each fact contributes to the problem and identify the useful ones. Based on this analysis, decide whether the original query can already be answered; if not, identify what information is still missing and formulate the next sub-question.
- In [[ ## fact_after_filter ## ]], if no fact is relevant, return an empty list: {"fact": []}
- In [[ ## question ## ]], use the filtered facts to propose the next sub-question to resolve. If the facts collected so far are sufficient to answer the original query, output <no question> as the termination signal to stop the loop.

Example:
[[ ## Original Query ## ]]: Where was the director of the film Inception born?
[[ ## fact_before_filter ## ]]: Inception was directed by Christopher Nolan; Christopher Nolan was born in Westminster, London; Inception won four Academy Awards.
[[ ## thought ## ]]: The first fact identifies Christopher Nolan as the director of Inception, and the second fact states he was born in Westminster, London. Together they directly answer the original query. The Academy Awards fact is irrelevant. Sufficient information has been gathered.
[[ ## fact_after_filter ## ]]: {"fact": ["Inception was directed by Christopher Nolan", "Christopher Nolan was born in Westminster, London"]}
[[ ## question ## ]]: <no question>

Input for step i:
[[ ## Original Query ## ]]: {query}
[[ ## fact_before_filter ## ]]: {fact_before_filter}
[[ ## historical_context ## ]]: {historical_context}

Output for step i:
[[ ## thought ## ]]:
[[ ## fact_after_filter ## ]]:
[[ ## question ## ]]:"""


# ---------------------------------------------------------------------------
# 3. ACMG - Triple Level (reasoning over RDF triples)
# ---------------------------------------------------------------------------
PROMPT_ACMG_TRIPLE_EN = """You are a careful reading comprehension assistant. Your task is to analyze the provided RDF triples and extract useful information to answer the corresponding query.
Start your response after "Thought: ", where you lay out your step-by-step reasoning leading to the conclusion.
If the provided information cannot answer the query, output Unanswerable.
End with "Answer: " giving a short, decisive answer with no extra explanation.

Example:
Triples: ("Inception", "directed by", "Christopher Nolan"), ("Christopher Nolan", "born in", "London"), ("Inception", "released in", "2010")
Query: Where was the director of Inception born?
Thought: The triple ("Inception", "directed by", "Christopher Nolan") identifies Christopher Nolan as the director. The triple ("Christopher Nolan", "born in", "London") gives his birthplace as London. Therefore, the answer is London.
Answer: London.

Unanswerable example:
Triples: ("Inception", "released in", "2010")
Query: What was the production budget of Inception?
Thought: The provided triple only states the release year of Inception and contains no information about its production budget.
Answer: Unanswerable

Input:
Triples: {triples}
Query: {query}

Output:
Thought:"""


# ---------------------------------------------------------------------------
# 4. ACMG - Sentence / Passage Level (unified Thought: / Answer: / Unanswerable)
# ---------------------------------------------------------------------------
PROMPT_ACMG_SENTENCE_EN = """You are a careful reading comprehension assistant. Your task is to analyze the provided sentence to answer the query accurately.
Start your response after "Thought: ", reasoning step by step based strictly on the sentence.
If the sentence does not contain enough information to answer the query, output Unanswerable.
End with "Answer: " giving a short, decisive answer with no extra explanation.

Example:
Sentence: The Eiffel Tower was completed in 1889 in Paris, France.
Query: In what year was the Eiffel Tower completed?
Thought: The sentence explicitly states that the Eiffel Tower was completed in 1889.
Answer: 1889.

Input:
Sentence: {sentence}
Query: {query}

Output:
Thought:"""


PROMPT_ACMG_PASSAGE_EN = """You are a careful reading comprehension assistant. Your task is to analyze the provided passage and connect relevant details to answer the query accurately.
Start your response after "Thought: ", presenting your reasoning based on the details in the passage.
If the passage does not contain enough information to answer the query, output Unanswerable.
End with "Answer: " giving a short, decisive answer with no extra explanation.

Example:
Passage: Marie Curie conducted pioneering research on radioactivity. She was the first woman to win a Nobel Prize, receiving the Nobel Prize in Physics in 1903.
Query: In what year did Marie Curie win her first Nobel Prize?
Thought: The passage states that Marie Curie was the first woman to win a Nobel Prize and received the Nobel Prize in Physics in 1903.
Answer: 1903.

Input:
Passage: {passage}
Query: {query}

Output:
Thought:"""


PROMPTS_EN = {
    "ner_triple": PROMPT_NER_TRIPLE_EN,
    "integration": PROMPT_INTEGRATION_EN,
    "acmg_triple": PROMPT_ACMG_TRIPLE_EN,
    "acmg_sentence": PROMPT_ACMG_SENTENCE_EN,
    "acmg_passage": PROMPT_ACMG_PASSAGE_EN,
}
