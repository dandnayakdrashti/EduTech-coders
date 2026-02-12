import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
API_KEY="your_api_key"
SEARCH_ENGINE_ID="your_serach_engine_id"
def google_search(query):
    url=f"https://www.googleapis.com/customsearch/v1?q={query}&key={API_KEY}&cx={SEARCH_ENGINE_ID}"
    response=requests.get(url)
    return response.json()

#Natural language processing
# --------------------------------------
# Function to Extract Text from PDF
# --------------------------------------
def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as file:#file handling
        reader = PyPDF2.PdfReader(file)
     
     
        for page in reader.pages:
            text += page.extract_text()
    return text


# --------------------------------------
# Assignment Evaluation Agent
# --------------------------------------
class AssignmentEvaluationAgent:

    def __init__(self, model_answer_text, max_marks):
        self.model_answer = model_answer_text
        self.max_marks = max_marks
        self.vectorizer = TfidfVectorizer()

    def evaluate(self, student_answer_text):

        documents = [self.model_answer, student_answer_text]
        tfidf_matrix = self.vectorizer.fit_transform(documents)

        similarity_score = cosine_similarity(
            tfidf_matrix[0:1], tfidf_matrix[1:2]
        )[0][0]

        marks = round(similarity_score * self.max_marks, 2)

        return similarity_score * 100, marks
    


# --------------------------------------
# Example Usage
# --------------------------------------

if __name__ == "__main__":

    # Upload teacher model answer PDF
    model_pdf = "model_answer.pdf"
    model_text = extract_text_from_pdf(model_pdf)

    # Upload student answer PDF
    student_pdf = "student_answer.pdf"
    student_text = extract_text_from_pdf(student_pdf)

    agent = AssignmentEvaluationAgent(model_text, 10)

    similarity, marks = agent.evaluate(student_text)

    print("\n===== PDF Assignment Evaluation Result =====")
    print("Similarity:", round(similarity, 2), "%")
    print("Marks:", marks, "/ 10")
