# COEN870 Implementation Report

## Title
**Development of a Hausa-Based University Administrative Chatbot Using Retrieval-Based Natural Language Processing: An ABU Zaria Case Study**

**Student:** Abdulazeez Lawali  
**Registration number:** P25EGCP8044  
**Programme:** MSc Artificial Intelligence  
**Department:** Computer Engineering, Ahmadu Bello University, Zaria  
**Course:** COEN870 — Natural Language Processing

## 1. Introduction
University administrative handbooks contain information that students and staff need to locate quickly. This project explores a Hausa-language question-answering interface grounded in the Ahmadu Bello University Handbook of Administrative Procedures. The aim is to demonstrate retrieval of existing, source-linked Hausa answers and to abstain when the available dataset does not support a response.

## 2. Data
The active dataset contains 49 records: 29 supported question-answer records and 20 unsupported questions reserved for abstention testing. S09 was excluded from the active CSV in accordance with the project freeze decision. Only three records have the exact `REVIEWED` status. Twenty-six supported records are user-approved but still await independent Hausa linguistic review. The data is therefore suitable for a limited prototype demonstration, not a defensible supervised classifier benchmark.

Two page references were corrected after checking the supplied handbook PDF:
- C002: printed page 129 (PDF physical page 143), section 10.2(iv), requiring three academic referees.
- S07: printed page 67 (PDF physical page 81), section 6.5(iv), requiring acknowledgement of complaints within five working days and communication of intended action within five working days.

## 3. Method and implementation
The implemented application is a retrieval-based prototype:
1. Normalize each Hausa question using Unicode NFC normalization and lowercase conversion.
2. Represent questions using TF-IDF character-boundary n-grams (`char_wb`, n-gram range 2–5).
3. Compare the user's query with stored Hausa questions using cosine similarity.
4. Return the pre-written Hausa answer associated with the closest supported question when the score meets a provisional threshold of 0.45.
5. Abstain and direct the user to the relevant university office when the score is below the threshold.

The interface is implemented in Streamlit. It displays the answer, closest stored question, dataset record ID, printed handbook page and similarity score.

## 4. Research grounding
The broader project plan refers to Adewumi et al. (2023), *AfriWOZ: Corpus for Exploiting Cross-Lingual Transfer for Dialogue Generation in Low-Resource, African Languages* (IJCNN 2023; DOI: 10.1109/IJCNN54540.2023.10191208). The present implementation adopts the general motivation of building and carefully reviewing dialogue resources for a low-resource African language. It does **not** reproduce the AfriWOZ corpus, model, or full experimental methodology.

## 5. Implementation status
The delivered prototype implements one retrieval baseline: character n-gram TF-IDF with cosine similarity and a provisional abstention threshold. It is dataset-backed and does not generate new answers. It is not a complete generative RAG system.

The lecturer's broader comparative requirements have not been completed. No three-technique comparison (for example c-TF-IDF, Model2Vec and BERTopic) and no two-model classifier comparison (for example SVM and FastKAN) have been run on a defensible Hausa split. No training or evaluation metrics are reported. The strict review gate has only three exact `REVIEWED` records, which is insufficient for a meaningful multiclass train/validation/test experiment.

## 6. Limitations
- Independent Hausa linguistic review remains incomplete.
- The retrieval threshold is provisional and not calibrated on a held-out validation set.
- TF-IDF similarity is lexical similarity, not a probability or guarantee of semantic correctness.
- The app retrieves pre-written dataset answers; it does not synthesize answers or perform full generative RAG.
- Unsupported examples are included to test abstention, but systematic end-to-end evaluation has not been completed.
- The prototype should not be treated as an official university information service.

## 7. Conclusion
A limited Hausa administrative retrieval prototype has been prepared using a source-linked dataset and a Streamlit interface. The handbook page references for C002 and S07 were corrected. The package is a demonstrable implementation baseline, not a completed comparative NLP experiment. Further independent review, grouped data splitting, model comparisons, threshold calibration and evaluation are required before making performance claims.

## References
Adewumi, T., et al. (2023). *AfriWOZ: Corpus for Exploiting Cross-Lingual Transfer for Dialogue Generation in Low-Resource, African Languages*. Proceedings of the International Joint Conference on Neural Networks (IJCNN). https://doi.org/10.1109/IJCNN54540.2023.10191208

Ahmadu Bello University. (2025). *Handbook of Administrative Procedures* (updated 21 March 2025).
