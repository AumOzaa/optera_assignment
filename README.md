# Optera Assignment

## Requiremets :
- python 3.10+
- ollama

Current implementation uses : 
- gemma4:e4b — lightweight image classification
- gemma4:31b-cloud — document information extraction

## Clone : 
```bash
git clone https://github.com/AumOzaa/optera_assignment.git
cd optera_assignment
```

## Installing Ollama :
```bash
# Check for ollama : 
ollama --version

# Or install ollama if not there :
curl -fsSL https://ollama.com/install.sh | sh

# Pull the models : 
ollama pull gemma4:e2b
ollama pull gemma4:31b-cloud
```

## Set up Python Environment:
```bash
python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

## Add Images to images/
Add images into the images folder

## Run the pipeline :
```bash
python3 main.py ## The current on is set to run v3, uncomment the lines marked to run the v2 and v1 experiment
```

## Outputs :
```bash
cd outputs

# Evaluate the outputs:
python3 eval.py
```

# Finally  :
Check the [DESIGN.md](./DESIGN.md) and [RESULTS.md](./RESULTS.md)
