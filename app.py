from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Win money now",
    "Claim your free prize",
    "Congratulations you won cash",
    "Meeting at 3 PM",
    "Project submission today",
    "Please attend the class"
]

labels = [1, 1, 1, 0, 0, 0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)
user_email = input("Enter Email Text: ")

user_vector = vectorizer.transform([user_email])

prediction = model.predict(user_vector)

if prediction[0] == 1:
    print("\nResult: Spam Email")
else:
    print("\nResult: Not Spam")