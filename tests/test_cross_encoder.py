from sentence_transformers import CrossEncoder

def main():
    
    model=CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

    query = "How many WFH days are allowed?"

    chunks = [
        "Employees are allowed a maximum of 6 WFH days per quarter.",

        "Employees must submit their leave requests through HRMS.",

        "The company provides health insurance to employees.",

        "Unused WFH days cannot be carried forward to the next quarter.",
    ]

    pairs = [(query, chunk) for chunk in chunks]

    scores = model.predict(pairs)

    ranked_chunks = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)

    print(f"Query: {query}")
    print("-" * 100)

    print(f"Ranked Chunks")

    print("=" * 100)

    for rank, (chunk, score) in enumerate(ranked_chunks, start=1):
        print(f"{rank}. Chunk: {chunk}")
        print(f"   Score: {score:.4f}")
        print("-" * 100)
    


if __name__ == "__main__":
    main()
