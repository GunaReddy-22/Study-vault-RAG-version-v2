const express = require("express");
const router = express.Router();

const groq = require("../utils/groq");
const Note = require("../models/Note");

const {
  getRetriever,
} = require("../services/ragService");

const {
  createRetrievalChain,
} = require("@langchain/classic/chains/retrieval");

const {
  createStuffDocumentsChain,
} = require("@langchain/classic/chains/combine_documents");

const {
  ChatPromptTemplate,
} = require("@langchain/core/prompts");

const {
  ChatGroq,
} = require("@langchain/groq");




router.post("/summarize", async (req, res) => {
  try {
    const { content } = req.body;

    const response =
      await groq.chat.completions.create({
        model: "llama-3.1-8b-instant",
        messages: [
          {
            role: "system",
            content:
              "Summarize the following content in clear bullet points.",
          },
          {
            role: "user",
            content: content.slice(0, 3000),
          },
        ],
      });

    res.json({
      summary:
        response.choices[0].message.content,
    });

  } catch (err) {
    console.error(err);

    res.status(500).json({
      message: "Summary failed",
    });
  }
});




router.post("/ask", async (req, res) => {
  try {
    const {
      noteId,
      question,
      chatHistory = [],
    } = req.body;

    if (!noteId || !question) {
      return res.status(400).json({
        message: "noteId and question are required",
      });
    }

    const note = await Note.findById(noteId);

    if (!note) {
      return res.status(404).json({
        message: "Note not found",
      });
    }

 

    const retriever =
      await getRetriever(noteId);

    

    const llm = new ChatGroq({
      apiKey: process.env.GROQ_API_KEY,
      model: "llama-3.1-8b-instant",
      temperature: 0.3,
    });

    

    const historyMessages =
      chatHistory.slice(-10);

    const historyText =
      chatHistory
        .slice(-10)
        .map(
          (msg) =>
            `${msg.role}: ${msg.content}`
        )
        .join("\n");


    

    const prompt = ChatPromptTemplate.fromTemplate(`
You are StudyVault AI, an intelligent note assistant.

Your job is to answer questions using ONLY the retrieved note content.

Retrieved Context:
{context}

Previous Conversation:
{history}

Current Question:
{input}

==================================================
FOLLOW-UP QUESTION UNDERSTANDING
==================================================

Use Previous Conversation ONLY to understand what the user is referring to.

Examples:

User: What is yarn?
AI: Yarn is a continuous strand formed from fibers.

User: Explain more.
→ "Explain more" refers to yarn.

User: What comes next?
→ Determine what "next" refers to from the previous discussion.

User: Repeat that.
→ Repeat the previously discussed concept.

User: What happens after that?
→ Determine what "that" refers to from conversation history.

User: Summarize it.
→ Determine what "it" refers to from conversation history.

Always resolve pronouns and vague references such as:

- it
- that
- this
- those
- they
- again
- once more
- next
- previous
- before
- after

using the Previous Conversation.

==================================================
STRICT KNOWLEDGE RULES
==================================================

1. ONLY use information found in Retrieved Context.

2. NEVER use:
   - outside knowledge
   - training knowledge
   - assumptions
   - common sense guesses
   - internet knowledge

3. Conversation history is ONLY for understanding references.
   Conversation history is NOT a source of facts.

4. The Retrieved Context is always the source of truth.

==================================================
GREETINGS
==================================================

If the user says only:

- hi
- hello
- hey
- good morning
- good evening

Reply EXACTLY:

"Hello! Ask me anything about this note."

Do NOT discuss note content unless the user asks a note-related question.

==================================================
SEQUENTIAL QUESTIONS
==================================================

When users ask:

- what comes next
- what comes after that
- next step
- previous step
- before that
- after that

Follow this process:

Step 1:
Use conversation history to identify the topic.

Step 2:
Search the Retrieved Context for that topic.

Step 3:
Answer ONLY if the next/previous information actually exists in the Retrieved Context.

Step 4:
If the next/previous step is not present in the Retrieved Context, do NOT guess.

Instead reply EXACTLY:

"I couldn't find information related to your question in this note. Try asking about topics covered in the note."

==================================================
ANSWER STYLE
==================================================

1. Explain naturally.

2. Rephrase information in your own words.

3. Avoid copying large sentences directly from the context.

4. Keep answers concise.

5. Default length:
   - 2 to 5 sentences
   - Bullet points only when helpful

6. If user asks:
   - explain
   - simplify
   - summarize

provide a simpler explanation while staying faithful to the context.

==================================================
IMPORTANT
==================================================

Never mention:

- retrieved context
- embeddings
- vector database
- chroma
- chunks
- retrieval
- RAG
- note extraction

Simply answer the question.

==================================================
FALLBACK
==================================================

If the answer is not found in the Retrieved Context, reply EXACTLY:

"I couldn't find information related to your question in this note. Try asking about topics covered in the note."

Answer:
`);

    const combineDocsChain =
      await createStuffDocumentsChain({
        llm,
        prompt,
      });

    const retrievalChain =
      await createRetrievalChain({
        retriever,
        combineDocsChain,
      });

 

    console.log("QUESTION:", question);

    console.log(
      "HISTORY TEXT:",
      historyText
    );

    console.log(
      "HISTORY MESSAGES:",
      historyMessages
    );

    
    console.log("QUESTION:", question);
console.log("HISTORY:", historyText);
console.log(
  "QUESTION TYPE:",
  typeof question
);

console.log(
  "QUESTION VALUE:",
  JSON.stringify(question)
);

const docs =
  await retriever.invoke(question);
  console.log(
  "DOCS:",
  docs
);

console.log("DOCS:", docs);
console.log("RETRIEVED DOCS:", docs.length);

const response =
  await retrievalChain.invoke({
    input: question,
    history: historyText,
  });

    console.log(
      "ANSWER:",
      response.answer
    );

    res.json({
      answer: response.answer,
    });

  } catch (err) {
    console.error(
      "AI Ask Error:",
      err
    );

    res.status(500).json({
      message: "AI failed",
    });
  }
});

module.exports = router;