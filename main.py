import pandas as pd
from dmia.classifiers import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn import linear_model
from sklearn.feature_extraction.text import TfidfVectorizer


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    train_df = pd.read_csv('./data/train.csv')
    review_summaries = list(train_df['Reviews_Summary'].values)
    review_summaries = [l.lower() for l in review_summaries]
    vectorizer = TfidfVectorizer()
    tfidfed = vectorizer.fit_transform(review_summaries)
    X = tfidfed
    y = train_df.Prediction.values
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)

    # Обучите модель
    vectorizer = TfidfVectorizer(max_features=3000)
    clf = LogisticRegression()
    clf.train(X_train, y_train, verbose=True, learning_rate=1.0, num_iters=1000, batch_size=256, reg=1e-3)
    print("My model Train accuracy = %.3f" % accuracy_score(y_train, clf.predict(X_train)))
    print("My model Test accuracy = %.3f" % accuracy_score(y_test, clf.predict(X_test)))

    clf = linear_model.SGDClassifier(max_iter=1000, random_state=42, loss="log_loss", penalty="l2", alpha=1e-3,
                                     eta0=1.0, learning_rate="constant")
    clf.fit(X_train, y_train)
    print("sklearn Train accuracy = %.3f" % accuracy_score(y_train, clf.predict(X_train)))
    print("sklearn Test accuracy = %.3f" % accuracy_score(y_test, clf.predict(X_test)))


