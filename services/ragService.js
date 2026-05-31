require("dotenv").config();

const { HuggingFaceInferenceEmbeddings } =
  require("@langchain/community/embeddings/hf");

const { Chroma } =
  require("@langchain/community/vectorstores/chroma");

const {
  RecursiveCharacterTextSplitter,
} = require("@langchain/textsplitters");

const embeddings =
  new HuggingFaceInferenceEmbeddings({
    apiKey: process.env.HUGGINGFACE_API_KEY,
    model: "sentence-transformers/all-MiniLM-L6-v2",
  });
console.log(
  "HF KEY EXISTS:",
  !!process.env.HUGGINGFACE_API_KEY
);

const splitter =
  new RecursiveCharacterTextSplitter({
    chunkSize: 800,
    chunkOverlap: 150,
  });

const CHROMA_URL = "http://localhost:8000";

const indexNote = async (noteId, text) => {
  const docs = await splitter.createDocuments(
    [text],
    [{ noteId }]
  );

  await Chroma.fromDocuments(
    docs,
    embeddings,
    {
      collectionName: `note_${noteId}`,
      url: CHROMA_URL,
    }
  );

  return docs.length;
};

const getRetriever = async (noteId) => {
  const vectorStore =
    await Chroma.fromExistingCollection(
      embeddings,
      {
        collectionName: `note_${noteId}`,
        url: CHROMA_URL,
      }
    );

  console.log(
    "COLLECTION:",
    `note_${noteId}`
  );

  return vectorStore.asRetriever(3);
};

module.exports = {
  indexNote,
  getRetriever,
};