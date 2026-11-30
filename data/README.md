# Data

Download **Accidents.zip** ("Accident Injuries Data Set") from MSHA Open Government Data:
https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp
Field definitions: https://arlweb.msha.gov/OpenGovernmentData/DataSets/Accidents_Definition_File.txt

Put it in `data/raw/Accidents.zip`, then run `python src/prepare_data.py --src data/raw/Accidents.zip`.
The data is a U.S. Government work (public domain). MSHA updates the file weekly, so note the download date: this copy was downloaded on 22 November 2026.

Note: every field in Accidents.txt is wrapped in double quotes; prepare_data.py handles this. `data/processed/` is included so Kaggle runs can start without re-downloading.
