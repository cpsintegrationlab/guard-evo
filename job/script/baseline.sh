python job/biglucose.py &
sleep 5
python job/glucose.py &
sleep 5
python job/biglucose.py JobParams.job_name=biglucose_augobs JobParams.experiment_name=augobs &
sleep 5
python job/glucose.py JobParams.job_name=glucose_augobs JobParams.experiment_name=augobs

