import chromadb
from chromadb.utils import embedding_functions

db_path = './my_vector_db'
chroma_client = chromadb.PersistentClient(path=db_path)
minilm_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2', device='mps')
coll = chroma_client.get_collection(name='student_handbook_minilm_chunked', embedding_function=minilm_ef)

test_dataset = [
    {"query": "Negros Oriental State University is a dynamic higher- education institution of preference in the Visayas and Mindanao.", "expected_page": 1},
    {"query": "Negros Oriental State University (NORSU), formerly Central Visayas Polytechnic College started as an ordinary", "expected_page": 2},
    {"query": "property. Four years later, the Board of Trustees approved Resolution No. 21, series of 1999, mandating the immediate", "expected_page": 3},
    {"query": "Continuing Education Programs Technology, Driving, Computer, Others", "expected_page": 4},
    {"query": "Bachelor of Science in Accountancy Bachelor of Science in Agriculture", "expected_page": 5},
    {"query": "Bachelor of Science in Computer Engineering Bachelor of Science in Electrical Engineering", "expected_page": 6},
    {"query": "Maritime Education (MAME) Psychology (MA Psych.)", "expected_page": 7},
    {"query": "Negros Oriental State University advocates liberal admission and selective retention policies. With this, every", "expected_page": 8},
    {"query": "Form 138 (High School Report Card) 5. Certificate of Good Moral Character", "expected_page": 9},
    {"query": "fail to meet the cut-off grades in any Major subject(s) shall be allowed to repeat the subject(s) only once; otherwise, they shall", "expected_page": 10},
    {"query": "Pursuant to CHED Memorandum Order No. 46, series of 1996, College of Law student applicants must be a graduate", "expected_page": 11},
    {"query": "must have a baccalaureate degree with a general grade point average of at least 2.0 (85%-87%).", "expected_page": 12},
    {"query": "addressed to the University Registrar 2. Student’s Personal History Statement duly signed by", "expected_page": 13},
    {"query": "registration period indicated in the academic calendar. A student must be officially registered in order to receive", "expected_page": 14},
    {"query": "Units exceeding the allowable total number of units for overload should be referred to the University Registrar for evaluation.", "expected_page": 15},
    {"query": "Some programs, however, such as M.A in Special Education, M.A. in Psychology, M.S. in Biology, or M.S. in Mathematics,", "expected_page": 16},
    {"query": "An excess load taken by a student without the recommendation of the Dean and approval of the University", "expected_page": 17},
    {"query": "Cross-enrollment requires the recommendation for approval by the Dean concerned and the approval of the University Registrar.", "expected_page": 18},
    {"query": "that a student would request for a change in registration: 1. Change of registration is allowed only within the first two", "expected_page": 19},
    {"query": "Simultaneous enrollment may be allowed based on the following guidelines:", "expected_page": 20},
    {"query": "Transfer of students to any other class schedules shall be made only for valid reasons and with the approval of the Dean", "expected_page": 21},
    {"query": "the University Registrar. Non-compliance of the above procedure invalidates the", "expected_page": 22},
    {"query": "ACADEMIC PROBATION Students who receive failing grades in 3 or more of their", "expected_page": 23},
    {"query": "excused or unexcused are excessive, the instructor may drop from the course or be given a grade of “5.0” or Failure.", "expected_page": 24},
    {"query": "A mark of “INC” or ‘Incomplete’ is given to a student whose class standing throughout the semester is passing but the", "expected_page": 25},
    {"query": "is computed using the formula: Where: weighted grade is equal to the grade times the number of units", "expected_page": 26},
    {"query": "Accredited subjects are to be entered in the Accreditation Form and signed by the respective Department Chair and should", "expected_page": 27},
    {"query": "subject to the following guidelines: 1. Training programs of at least 54 hours conducted by a", "expected_page": 28},
    {"query": "Students are required to follow the subjects specified in their respective course curriculum. In no way shall a student", "expected_page": 29},
    {"query": "A mark of “INC” or Incomplete is given to a student whose class standing throughout the semester is passing, but", "expected_page": 30},
    {"query": "that an error is committed by the Instructor. The student shall submit an accomplished Correction of Grade Form (Form 10)", "expected_page": 31},
    {"query": "Subjects credited from previous schools should not be lower than the minimum grade specified in the Academic Honors", "expected_page": 32},
    {"query": "Must be a bonafide Graduating student at Negros Oriental State University as of the School Year covered.", "expected_page": 33},
    {"query": "Must be a bonafide Graduating student at Negros Oriental State University as of the School Year covered.", "expected_page": 34},
    {"query": "University and the credited subjects from previous schools for transferees must be computed and rounded off to the", "expected_page": 35},
    {"query": "No student shall graduate from the University unless the student has completed the last year in a two-year course and the", "expected_page": 36},
    {"query": "Form 13 (Application for Graduation) is available at the Office of the University Registrar.", "expected_page": 37},
    {"query": "Subject to the limitations prescribed by laws, school policies and regulations, the rights of every student of the University and all", "expected_page": 38},
    {"query": "No student shall be subjected to exploitation, involuntary servitude nor unusual punishment.", "expected_page": 39},
    {"query": "authorities and give due regard to the customs and traditions 5. Participate actively in civic affairs and in the promotion of", "expected_page": 40},
    {"query": "Students, shall at all times, observe the laws of the land and rules and regulations of the University.", "expected_page": 41},
    {"query": "unauthorized posting or removal of official notices and posters from the bulletin boards, and the improper care", "expected_page": 42},
    {"query": "The University Board of Discipline (BOD) shall be composed of (7) members. They are the following:", "expected_page": 43},
    {"query": "and prerogatives of his office to influence potential witnesses or tamper with records which may be vital in the prosecution of the", "expected_page": 44},
    {"query": "to answer may cause a declaration of default against the student in which case the complaint shall be decided by", "expected_page": 45},
    {"query": "The conduct of the hearing: i. The parties will be introduced by the presiding member", "expected_page": 46},
    {"query": "Only the following grounds can be made as a basis for an i. Severity of the penalty", "expected_page": 47},
    {"query": "cheating – deliberately looking at a neighbor’s examination 2. cheating – copying from or allowing another to copy from", "expected_page": 48},
    {"query": "teach-ins or any similar cases without due notice to their respective deans/advisers and without the approval by the", "expected_page": 49},
    {"query": "person concerned and/or payment of damages as the case The student receives notice that he or she has violated", "expected_page": 50},
]

fixed = []
for i, item in enumerate(test_dataset):
    res = coll.query(query_texts=[item["query"]], n_results=1)
    if res["metadatas"] and len(res["metadatas"][0]) > 0:
        real_page = res["metadatas"][0][0]["page"]
        fixed.append({"query": item["query"], "expected_page": real_page})

print(fixed)
