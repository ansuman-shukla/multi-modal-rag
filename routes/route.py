import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from service.services import add_document, query_documents

router = APIRouter()

@router.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a PDF document."""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(400, detail="Only PDF files are allowed")
    
    try:
        result = await add_document(file)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(500, detail=str(e))

@router.post("/query")
async def process_query(query: str):
    """Process a query using multimodal RAG."""
    try:
        result = await query_documents(query)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(500, detail=str(e))