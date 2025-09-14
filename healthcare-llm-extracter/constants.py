class Constants:
    CHUNK_SIZE = 2000
    CHUNK_OVERLAP = 100
    SUMMARY_TEMPLATE = """
        You are an assistant tasked with summarizing medical document chunks.
        Give a concise summary that preserves important medical information including:
        - Patient details (name, age, ID, etc.)
        - Medical conditions and diagnoses
        - Medications and treatments
        - Dates and physician names
        - Key medical findings
        
        Text chunk: {element}
        
        Summary:
    """
    EXTRACTED_STRUCTURED_DATA_TEMPLATE = """
        You are a medical data extraction assistant. 
        Analyze the following medical document content and extract structured information.
        
        {format_instructions}
        
        Medical Document Content:
        {content}
        
        Extract all relevant information and format as requested:
    """