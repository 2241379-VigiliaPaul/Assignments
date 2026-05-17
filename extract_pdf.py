import PyPDF2
import os

def extract_text_from_pdf(pdf_path, output_path):
    if not os.path.exists(pdf_path):
        with open(output_path, 'w') as out_file:
            out_file.write(f"Error: File not found at {pdf_path}")
        return
    
    try:
        with open(pdf_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
        
        with open(output_path, 'w', encoding='utf-8') as out_file:
            out_file.write(text)
            
    except Exception as e:
        with open(output_path, 'w') as out_file:
            out_file.write(f"An error occurred: {e}")

pdf_path = r'c:\Users\vigil\Desktop\Assignments\Paper_AxiomaticBasis_Hoare69.pdf'
output_path = r'c:\Users\vigil\Desktop\Assignments\pdf_content.txt'
extract_text_from_pdf(pdf_path, output_path)
print(f"Text extracted to {output_path}")
