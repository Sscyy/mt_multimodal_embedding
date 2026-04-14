from pyspark.sql import SparkSession

def get_sparkSession(local=False):
    if local:
        spark = SparkSession.builder.master("local").appName("spark-hisrecall").getOrCreate()
    else:
        spark = SparkSession.builder.enableHiveSupport().getOrCreate()
    
    return spark

