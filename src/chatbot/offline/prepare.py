from langchain_pymupdf_layout import PyMuPDFLayoutLoader

loader = PyMuPDFLayoutLoader(file_path="data/constitution_1973.pdf", mode="markdown")
docs = loader.load()
