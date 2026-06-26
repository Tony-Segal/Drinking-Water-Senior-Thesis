from pypdf import PdfReader, PdfWriter

def replace_multiple_pages(source_pdf, replacement_pdf, output_pdf, pages_to_replace):
    # Convert 1-based page numbers to 0-based Python indices
    # e.g., Page 6 becomes index 5
    indices_to_replace = {num - 1 for num in pages_to_replace}
    
    reader_source = PdfReader(source_pdf)
    reader_replace = PdfReader(replacement_pdf)
    writer = PdfWriter()
    
    total_pages = len(reader_source.pages)
    
    for i in range(total_pages):
        if i in indices_to_replace:
            # Swap with the equivalent page from the replacement document
            writer.add_page(reader_replace.pages[i])
        else:
            # Keep the original page
            writer.add_page(reader_source.pages[i])
            
    with open(output_pdf, "wb") as f:
        writer.write(f)

# Specific list of pages to swap
target_pages = [6, 10, 11, 13, 15, 22, 25, 37, 38]

replace_multiple_pages(
    "Drought_on_Drinking_Water_Quality_(Final).pdf", 
    "Drought_on_Drinking_Water_Quality_copy.pdf", 
    "Drought_on_Drinking_Water_Quality_(Updated).pdf", 
    target_pages
    )
