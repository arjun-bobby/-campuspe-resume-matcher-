"""Hand-curated skills taxonomy and skill extraction.

Format of SKILLS_SPEC: one block per domain, one line per canonical skill:
    canonical name: alias1, alias2, ...
The canonical name itself is always an alias. Matching is case-insensitive with
alphanumeric boundaries, so "sql" does not match inside "nosql" (that has its own entry).

Why a hand-made taxonomy rather than learned keywords? It keeps skill matching
explainable (the UI shows exactly which skills matched) and gives us a domain
label per skill, which we reuse for job/profile categories. Unknown skills are
still captured indirectly by the TF-IDF and embedding similarity features.
"""
import re
from functools import lru_cache

from .text import squash

SKILLS_SPEC = """
[software]
python: python3, python 3
java: core java, j2ee, jee, java ee, java se
javascript: js, ecmascript, es6
typescript: ts
c++: cpp
c#: c sharp, csharp
.net: dotnet, asp.net, .net core, vb.net
golang: go lang
ruby on rails: rails, ruby
php: laravel
kotlin: kotlin
swift: ios development
react: reactjs, react.js, react native
angular: angularjs, angular.js
vue: vuejs, vue.js
node.js: nodejs, node, express.js, expressjs
html: html5
css: css3, sass, scss, bootstrap
spring: spring boot, springboot, spring mvc
django: django
flask: flask, fastapi
rest api: restful, rest apis, restful services, web services, api development
microservices: microservice
git: github, gitlab, bitbucket, version control
object oriented design: oop, ooad, ood, object oriented programming, object-oriented
software testing: qa testing, software testing, quality assurance, test cases, test automation, unit testing, junit, selenium
agile: scrum, kanban, sprint planning, agile methodology
sdlc: software development life cycle, software development lifecycle
embedded systems: embedded, firmware, rtos, microcontroller
salesforce: apex, salesforce.com, sfdc, lightning web components
servicenow: service now
sap: sap fico, sap erp, sap hana, s/4hana
oracle: oracle database, pl/sql, plsql
microsoft dynamics: dynamics 365, dynamics365, dynamics ax, d365
mobile development: android, ios
linux: unix, shell scripting, bash
security clearance: secret clearance, ts/sci, top secret, security clearance
cybersecurity: information security, network security, penetration testing, siem
[data]
sql: t-sql, tsql, mysql, postgresql, postgres, sql server, ms sql, sqlite
nosql: mongodb, cassandra, dynamodb, cosmos db
excel: microsoft excel, ms excel, advanced excel, vlookup, pivot tables, pivot table
power bi: powerbi
tableau: tableau
data analysis: data analytics, analytical skills, data analyst, analyzing data
data modeling: data modelling, data model, dimensional modeling, star schema
etl: data pipelines, data pipeline, ssis, informatica, data integration
data warehousing: data warehouse, snowflake, redshift, bigquery, teradata
big data: hadoop, hive, hdfs, mapreduce
spark: pyspark, apache spark, spark scala
databricks: databricks
kafka: apache kafka
machine learning: ml, scikit-learn, sklearn, predictive modeling, predictive modelling
deep learning: neural networks, tensorflow, pytorch, keras
nlp: natural language processing, text mining
statistics: statistical analysis, statistical modeling, regression analysis, hypothesis testing
r programming: rstudio, r language
sas: sas
data visualization: dashboards, dashboard, reporting tools, data visualisation
data governance: data quality, master data management, mdm
[cloud]
aws: amazon web services, ec2, s3, lambda, cloudformation
azure: microsoft azure, azure data factory, adf
gcp: google cloud, google cloud platform
docker: containers, containerization
kubernetes: k8s, openshift
ci/cd: jenkins, continuous integration, continuous delivery, github actions, devops
terraform: infrastructure as code, ansible
[finance]
accounting: accountant, accounting principles, bookkeeping
gaap: us gaap, generally accepted accounting principles, ifrs
accounts payable: a/p, ap processing
accounts receivable: a/r, ar collections, collections
general ledger: gl, ledger, journal entries, journal entry
month-end close: month end close, monthly close, month-end, closing process, year-end close
reconciliation: account reconciliation, bank reconciliation, reconciliations, reconcile
financial reporting: financial statements, financial statement, balance sheet, income statement, p&l
budgeting: budget, forecasting, financial planning, fp&a, variance analysis
audit: auditing, internal audit, external audit, sox, sarbanes-oxley
tax: taxation, tax returns, sales tax, tax compliance
payroll: payroll processing, adp
cpa: certified public accountant
quickbooks: quick books
erp systems: erp, netsuite, yardi, great plains, sage intacct
cost accounting: inventory costing, standard costing, cost analysis
fixed assets: depreciation, fixed asset
financial analysis: financial modeling, financial modelling, financial analyst
risk management: credit risk, market risk, risk assessment, basel
banking: financial services, investment banking, mutual funds, fund accounting
[business]
business analysis: business analyst, business requirements, requirements gathering, brd, functional specifications
project management: project manager, pmp, project planning, program management
product management: product manager, product owner, roadmap
stakeholder management: stakeholder, stakeholders, cross-functional
process improvement: lean, six sigma, process optimization, continuous improvement
user acceptance testing: uat
jira: confluence
microsoft office: ms office, microsoft word, powerpoint, outlook, office 365
operations management: operations management, logistics, supply chain, inventory management, procurement
customer service: customer support, client service, customer relations, client relations
sales: selling, sales experience, business development, account management, retail sales, lead generation
marketing: digital marketing, seo, social media, marketing campaigns, brand management
crm: hubspot, crm software
[healthcare]
patient care: patient care, clinical care, bedside care, patient assessment
medical terminology: medical records, emr, ehr, epic, hipaa
nursing: registered nurse, lpn, nurse, nursing care
medical assistant: cma, certified medical assistant, phlebotomy
[engineering]
autocad: cad, solidworks, catia, 3d modeling
electrical engineering: electrical, circuit design, pcb, electronics
mechanical engineering: mechanical design, manufacturing, machining
plc: plc programming, scada, controls systems, automation
fpga: verilog, vhdl, asic
quality control: quality inspection, iso 9001, inspection
[people]
human resources: hr, recruiting, recruitment, onboarding, talent acquisition
administrative support: administrative, data entry, scheduling, clerical, office management, receptionist
legal: paralegal, litigation, legal research, contract drafting
teaching: teacher, tutoring, curriculum development, classroom
[soft]
communication: communication skills, written communication, verbal communication, presentation skills
leadership: team lead, team leadership, mentoring, supervision, supervisor
teamwork: team player, collaboration, collaborative
problem solving: problem-solving, troubleshooting, critical thinking
attention to detail: detail-oriented, detail oriented, accuracy
time management: multitasking, multi-tasking, prioritization, organizational skills
"""
# Taxonomy revision log: v1 aliases "patient", "instruction", "compliance", "operations",
# "testing" and "rn" produced false matches in finance/IT JDs (found by manually checking
# a random sample of 8 parsed JDs); they were replaced by multi-word aliases.


def _parse_spec(spec: str):
    """Return {canonical: (domain, [aliases])}."""
    out, domain = {}, None
    for line in spec.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            domain = line.strip("[]")
            continue
        canonical, aliases = line.split(":", 1)
        names = {canonical.strip()} | {a.strip() for a in aliases.split(",") if a.strip()}
        out[canonical.strip()] = (domain, sorted(names, key=len, reverse=True))
    return out


SKILLS = _parse_spec(SKILLS_SPEC)
DOMAINS = sorted({d for d, _ in SKILLS.values()})
# Soft skills are reported but not used to decide the job/profile domain.
TECHNICAL_DOMAINS = [d for d in DOMAINS if d != "soft"]


@lru_cache(maxsize=1)
def _compiled():
    """Compile one regex per canonical skill plus a squashed pattern for long multi-word aliases."""
    compiled = []
    for canon, (domain, aliases) in SKILLS.items():
        pattern = "|".join(re.escape(a) for a in aliases)
        rx = re.compile(r"(?<![a-z0-9])(?:" + pattern + r")(?![a-z0-9])")
        # Squashed aliases catch "accountspayable" in text whose spaces were stripped by the scraper.
        # Only long ones (>=10 chars) to avoid false hits such as "ml" inside "html".
        squashed = [squash(a) for a in aliases if " " in a and len(squash(a)) >= 10]
        compiled.append((canon, domain, rx, squashed))
    return compiled


def find_skills(text: str) -> set:
    """Return the set of canonical skills mentioned in `text` (already cleaned)."""
    low = text.lower()
    sq = squash(text)
    found = set()
    for canon, _domain, rx, squashed in _compiled():
        if rx.search(low) or any(s in sq for s in squashed):
            found.add(canon)
    return found


def domain_profile(skills) -> dict:
    """Count skills per technical domain, e.g. {'finance': 7, 'data': 2, ...}."""
    counts = {d: 0 for d in TECHNICAL_DOMAINS}
    for s in skills:
        d = SKILLS[s][0]
        if d in counts:
            counts[d] += 1
    return counts


def main_domain(skills) -> str:
    """Most frequent technical domain, or 'unknown' when no technical skill is found."""
    counts = domain_profile(skills)
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "unknown"
