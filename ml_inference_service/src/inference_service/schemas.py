"""Request/response schemas."""                                                                                                                                   
                                                                                                                                                                  
from pydantic import BaseModel                                                                                                                                   
from typing import Literal                                                                                                                                     
                                                                                                                                                          
class PredictionRequest(BaseModel):                                                                                                                         
                                                                                                                                            
    """                                                                                                                                                           
    Schema for a single prediction request.                                                                                                                       
    These fields match the columns in the training data.                                                                                                          
    """                                                                                                                                                           
    creditscore: int                                                                                                                                              
    geography: Literal["France", "Spain", "Germany"]                                                                                                              
    gender: Literal["Male", "Female"]                                                                                                                             
    age: int                                                                                                                                                      
    tenure: int                                                                                                                                                   
    balance: float                                                                                                                                                
    numofproducts: int                                                                                                                                            
    hascrcard: int                                                                                                                                                
    isactivemember: int                                                                                                                                           
    estimatedsalary: float                                                                                                                                        
                                                                                                                                                                 
                                                                                                                                                                 
class PredictionResponse(BaseModel):                                                                                                                              
    """                                                                                                                                                           
    Schema for a single prediction response.                                                                                                                      
    Returns the predicted class (0 or 1).                                                                                                                         
    """                                                                                                                                                           
    prediction: int                                                                                                                                               
                                                                                                                                                                    
class SwitchModelRequest(BaseModel):                                                                                                                              
    """Request schema for switching the model."""                                                                                                                
    model_name: str