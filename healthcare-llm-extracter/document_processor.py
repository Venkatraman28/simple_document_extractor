import pdfplumber
import json
from typing import List
from constants import Constants
from schemas import ExtractedMedicalData, PatientInfo
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate

load_dotenv()

class DocumentProcessor:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chunks = []
        self.summaries = []
        self.combined_content = ""

    def extract_text_from_pdf(self, file_path: str):
        """Extract data from the pdf file"""
        print("Step 1: Extract the data from the pdf file...")
        texts = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text and text.strip():
                    texts.append(text)

        print(f"Total pages with texts: {len(texts)}")
        return texts

    def split_into_chunks(self, texts: List[str]):
        """Split text into manageable chunks"""
        print("\nStep 2: Split into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Constants.CHUNK_SIZE,
            chunk_overlap=Constants.CHUNK_OVERLAP
        )

        full_text = "\n\n".join(texts)
        self.chunks = text_splitter.split_text(full_text)
        print(f"Created {len(self.chunks)} chunks")

        if self.chunks:
            print(f"First chunk preview: {self.chunks[0][:200]}...")

    def create_summaries(self):
        """Create summaries for each chunk"""
        print("\nStep 3: Creating summaries for each chunk...")
        prompt_template = ChatPromptTemplate.from_template(template=Constants.SUMMARY_TEMPLATE)
        summarize_chain = prompt_template | self.llm

        batch_inputs = [
            {
                "element": chunk
            } for chunk in self.chunks
        ]

        summary_response = summarize_chain.batch(batch_inputs, {"max_concurrency": 3})
        self.summaries = [summary.content for summary in summary_response]

        print(f"Created {len(self.summaries)} summaries")
        if self.summaries:
            print(f"First summary: {self.summaries[0][:200]}...")

    def combine_summary(self):
        """Combine all summaries into a single document"""
        print("\nStep 4: Combining summaries...")
        self.combined_content = "\n\n== Chunk Summary ==\n\n".join(self.summaries)
        print(f"Combined content length: {len(self.combined_content)} characters")

    def extracted_structured_data(self) -> ExtractedMedicalData:
        """Extracted structured data using pydantic output parser"""
        print("\nStep 5: Extracting structured data...")

        parser = PydanticOutputParser(pydantic_object=ExtractedMedicalData)
        prompt = ChatPromptTemplate.from_template(template=Constants.EXTRACTED_STRUCTURED_DATA_TEMPLATE)
        chain = prompt | self.llm | parser
        try:
            result = chain.invoke({
                "content": self.combined_content,
                "format_instructions": parser.get_format_instructions()
            })
            print(f"Successfully extracted structured data")
            return result
        except Exception as e:
            print(f"Error in structured extraction: {e}")
            # Fallback: try with a simpler approach
            return self._fallback_extraction()

    def _fallback_extraction(self) -> ExtractedMedicalData:
        """Fallback method if structured extraction fails"""
        print("Using fallback extraction method...")

        simple_prompt = """Analyze this medical document and extract key information.
        Return the information in this exact JSON format:

        {
            "patient_info": {
                "name": "patient name or null",
                "age": patient_age_as_number_or_null,
                "gender": "gender or null",
                "id": "patient ID or null"
            },
            "conditions": [
                {
                    "condition": "condition name",
                    "severity": "severity or null",
                    "date_diagnosed": "date or null"
                }
            ],
            "medications": [
                {
                    "name": "medication name",
                    "dosage": "dosage or null",
                    "frequency": "frequency or null",
                    "instructions": "instructions or null"
                }
            ],
            "visit_date": "visit date or null",
            "doctor_name": "doctor name or null",
            "summary": "brief summary of the medical record"
        }

        Medical Document:
        """ + self.combined_content

        response = self.llm.invoke(simple_prompt)

        try:
            # Parse the JSON response
            json_data = json.loads(response.content)
            return ExtractedMedicalData(**json_data)
        except Exception as e:
            print(f"Fallback also failed: {e}")
            # Return empty structure
            return ExtractedMedicalData(
                patient_info=PatientInfo(),
                conditions=[],
                medications=[],
                summary="Failed to extract information",
                doctor_name=None,
                visit_date=None
            )

    def process_document(self, file_path: str) -> ExtractedMedicalData:
        """Main processing pipeline"""
        print("Processing document...")
        texts = self.extract_text_from_pdf(file_path)
        self.split_into_chunks(texts)
        self.create_summaries()
        self.combine_summary()
        structured_data = self.extracted_structured_data()
        return structured_data

    def save_results(self, data: ExtractedMedicalData, output_file: str = "extracted_medical_data.json"):
        """Save results to JSON file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data.dict(), f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_file}")


if __name__ == "__main__":
    processor = DocumentProcessor()

    # Process the document
    file_path = "data/pdf/fake_patient_records.pdf"
    extracted_data = processor.process_document(file_path)

    # Display results
    print("\n" + "=" * 50)
    print("EXTRACTED MEDICAL DATA")
    print("=" * 50)

    print(f"Patient: {extracted_data.patient_info.name}")
    print(f"Age: {extracted_data.patient_info.age}")
    print(f"Gender: {extracted_data.patient_info.gender}")
    print(f"Patient ID: {extracted_data.patient_info.id}")

    print(f"\nConditions:")
    for condition in extracted_data.conditions:
        print(f"  - {condition.condition} ({condition.severity})")

    print(f"\nMedications:")
    for med in extracted_data.medications:
        print(f"  - {med.name}: {med.dosage}, {med.frequency}")

    print(f"\nVisit Date: {extracted_data.visit_date}")
    print(f"Doctor: {extracted_data.doctor_name}")
    print(f"\nSummary: {extracted_data.summary}")

    # Save as JSON
    processor.save_results(extracted_data)

    # Also save as pretty JSON for viewing
    print(f"\nJSON Output:")
    print(json.dumps(extracted_data.dict(), indent=2))