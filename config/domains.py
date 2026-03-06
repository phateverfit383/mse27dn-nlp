DOMAIN_MAP = {
    "machine learning":"ai/ml","deep learning":"ai/ml","natural language processing":"ai/ml",
    "computer vision":"ai/ml","pytorch":"ai/ml","tensorflow":"ai/ml","scikit-learn":"ai/ml",
    "llm":"ai/ml","langchain":"ai/ml","huggingface":"ai/ml","rag":"ai/ml",
    "xgboost":"ai/ml","lightgbm":"ai/ml","mlflow":"ai/ml","embedding":"ai/ml",
    "pandas":"data","numpy":"data","spark":"data","kafka":"data","airflow":"data",
    "databricks":"data","hive":"data","presto":"data","dbt":"data",
    "snowflake":"data","bigquery":"data","redshift":"data","hadoop":"data",
    "nodejs":"backend","spring":"backend","spring boot":"backend","django":"backend",
    "flask":"backend","fastapi":"backend","express":"backend","nestjs":"backend",
    "laravel":"backend","ruby on rails":"backend","asp.net":"backend",
    "grpc":"backend","graphql":"backend","rest api":"backend","microservices":"backend",
    "react":"frontend","angular":"frontend","vue":"frontend","nextjs":"frontend",
    "nuxt":"frontend","redux":"frontend","tailwind":"frontend","html":"frontend",
    "css":"frontend","sass":"frontend","webpack":"frontend","vite":"frontend",
    "docker":"devops","kubernetes":"devops","terraform":"devops","jenkins":"devops",
    "ansible":"devops","helm":"devops","prometheus":"devops","grafana":"devops",
    "github actions":"devops","gitlab ci":"devops",
    "aws":"cloud","google cloud platform":"cloud","azure":"cloud","firebase":"cloud","cloudflare":"cloud",
    "selenium":"qa","cypress":"qa","playwright":"qa","pytest":"qa",
    "jest":"qa","mocha":"qa","test automation":"qa",
    "android":"mobile","ios":"mobile","flutter":"mobile","react native":"mobile","xamarin":"mobile",
}

DOMAIN_WEIGHTS = {
    "ai/ml":1.4,"data":1.3,"backend":1.2,"frontend":1.2,
    "devops":1.1,"cloud":1.1,"mobile":1.1,"qa":1.0
}

ADJACENT_DOMAINS = {
    "ai/ml":   {"data","backend"},
    "data":    {"ai/ml","backend","cloud"},
    "backend": {"devops","cloud","data"},
    "frontend":{"backend","mobile"},
    "devops":  {"cloud","backend"},
    "cloud":   {"devops","backend","data"},
    "mobile":  {"frontend","backend"},
    "qa":      {"backend","devops"},
}