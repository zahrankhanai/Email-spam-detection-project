import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

class RealEmailSpamClassifier:
    def __init__(self, dataset_path):
        # Advanced TF-IDF Vectorizer (Bekar words jaise 'the', 'is' ko filter karne ke liye)
        self.vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
        self.model = MultinomialNB()
        self.train_model(dataset_path)

    def train_model(self, dataset_path):
        try:
            # CSV file ko load karna
            df = pd.read_csv(dataset_path, encoding='latin-1')
            
            # v2 column mein text hai aur v1 column mein 'spam' ya 'ham' label hai
            X = df['v2']
            y = df['v1']
            
            # Text ko mathematical numbers mein convert karna
            X_vectorized = self.vectorizer.fit_transform(X)
            
            # Model ko data se train (fit) karna
            self.model.fit(X_vectorized, y)
            print("🎉 Success: Model trained on real-world dataset!")
        except Exception as e:
            messagebox.showerror("Error", f"Dataset file load nahi ho saki:\n{e}")

    def predict(self, text):
        text_vectorized = self.vectorizer.transform([text])
        prediction = self.model.predict(text_vectorized)
        return prediction[0]

class EmailSpamGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-World AI Spam Filter")
        
        # Apni dataset file ka naam pass kar rahe hain
        self.classifier = RealEmailSpamClassifier("spam.csv")
        self.create_widgets()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=16)
        main_frame.grid(row=0, column=0, sticky="NSEW")

        ttk.Label(main_frame, text="Email Subject:").grid(row=0, column=0, sticky="W")
        self.subject_entry = ttk.Entry(main_frame, width=60)
        self.subject_entry.grid(row=1, column=0, columnspan=2, sticky="WE", pady=(0, 8))

        ttk.Label(main_frame, text="Email Body:").grid(row=2, column=0, sticky="W")
        self.body_text = tk.Text(main_frame, width=60, height=12)
        self.body_text.grid(row=3, column=0, columnspan=2, sticky="WE")

        classify_button = ttk.Button(main_frame, text="AI Scan Email", command=self.classify_email)
        classify_button.grid(row=4, column=0, pady=12, sticky="W")

        self.result_label = ttk.Label(main_frame, text="Waiting for input...", font=(None, 11, "bold"))
        self.result_label.grid(row=5, column=0, columnspan=2, sticky="W")

    def classify_email(self):
        subject = self.subject_entry.get().strip()
        body = self.body_text.get("1.0", "end").strip()
        
        if not subject and not body:
            messagebox.showwarning("Khali Hai", "Please write something to scan.")
            return
            
        full_email = subject + " " + body
        result = self.classifier.predict(full_email)
        
        if result.lower() == "spam":
            self.result_label.config(text="⚠️ SECURITY ALERT: SPAM DETECTED", foreground="red")
        else:
            self.result_label.config(text="✅ SAFE: This email is clean (HAM)", foreground="green")

if __name__ == "__main__":
    root = tk.Tk()
    app = EmailSpamGUI(root)
    root.mainloop()
