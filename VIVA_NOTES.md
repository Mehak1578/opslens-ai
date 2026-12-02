# Viva Notes - OpsLens AI

## Pipeline in one line
Raw ticket -> clean_text -> TF-IDF -> classifier -> category/priority -> LLM summary -> SQLite -> dashboard.

## Key concepts
- **Supervised learning:** model learns from labelled past tickets (text -> category / priority).
- **Preprocessing:** lowercase, remove punctuation/numbers, stopwords, stemming (Porter). We keep words like "not", "all", "critical" because they carry meaning.
- **TF-IDF:** weights a word high if frequent in a ticket but rare across tickets. Bigrams capture phrases ("connection refused").
- **Naive Bayes:** word probabilities, assumes independent words; fast, good text baseline.
- **Logistic Regression:** linear boundary on TF-IDF, gives probabilities; strong for text.
- **Random Forest:** many decision trees voting; handles non-linear patterns, slower on sparse text.
- **Stratified split:** every class appears in train and test in the same proportion.
- **class_weight='balanced':** gives rare classes (P1) more importance.
- **Cross-validation (5-fold):** checks the score is stable, not luck of one split.

## Metrics
- **Accuracy** = correct / total.
- **Precision** = of tickets predicted P1, how many really were P1.
- **Recall** = of real P1 tickets, how many we caught. **Most important for P1** (a missed critical incident is costly).
- **F1** = harmonic mean of precision and recall.
- **Macro vs weighted:** macro averages classes equally; weighted accounts for class size.
- **Confusion matrix:** rows = actual, columns = predicted; diagonal = correct, off-diagonal shows which classes get confused (e.g. P2 vs P3).

## Likely questions
1. **Why TF-IDF and not raw counts?** Down-weights common words so informative words dominate.
2. **Why did Logistic Regression win for priority?** Priority depends on impact phrases ("all users", "production down") that are linearly separable in TF-IDF space; Naive Bayes' independence assumption hurts there.
3. **Why is accuracy not enough?** With imbalance, a model can score high while missing P1. Check recall/F1 per class.
4. **Is the data real?** Synthetic with noise (vague tickets, ~6% priority and 3% category label noise); real data would score lower.
5. **How is the LLM used?** Prompted as an SRE with title, description and predicted labels; output is a hypothesis. Hallucination risk is stated on screen. Fallback template if no key.
6. **How are passwords stored?** PBKDF2-SHA256 with a random salt per user, never plain text.
7. **How would you improve it?** Real data, BERT embeddings, feedback loop for corrections, hyperparameter tuning (GridSearchCV), SMOTE/oversampling.
