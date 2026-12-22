from datetime import timedelta

# Maximum length of fields that describe a value in human readable, free-form text.
MAX_LENGTH_OF_DESCRIPTION_VALUE = 2000

# Maximum length of an email address.
MAX_LENGTH_OF_EMAIL_VALUE = 64

# Maximum length of fields that contain identifiers such as primary keys, UUIDs, etc.
MAX_LENGTH_OF_ID_VALUE = 64

# Maximum length of a DNS domain name that we accept.
MAX_LENGTH_OF_DOMAIN_VALUE = 128

# Maximum number of email domains that may have domain settings.
MAX_NUMBER_OF_DOMAIN_SETTINGS = 100

# Maximum length of the text of a feedback item.
MAX_LENGTH_OF_FEEDBACK_TEXT = 5000

# Maximum number of tags on a feedback item.
MAX_NUMBER_OF_FEEDBACK_TAGS = 10

# Maximum length of fields that hold URLs.
MAX_LENGTH_OF_URL_VALUE = 500

# Maximum length of fields that contain names of things (such as experiment name, participant types, Arm names).
MAX_LENGTH_OF_NAME_VALUE = 100

# Maximum length of a data warehouse column name: BigQuery allows 300 characters, Postgres 63 bytes and Redshift 127.
MAX_LENGTH_OF_FIELD_NAME = 300

# Maximum length of fields that contain unique identifiers for participants.
MAX_LENGTH_OF_PARTICIPANT_ID_VALUE = 64

# Maximum length of fields that contain cluster identifiers.
MAX_LENGTH_OF_CLUSTER_KEY_VALUE = 100

# Maximum number of arms allowed in an experiment.
MAX_NUMBER_OF_ARMS = 20

# Top-Two Thompson Sampling: minimum number of arms to activate Top-Two selection.
# With fewer arms, regular Thompson Sampling is used.
TOP_TWO_MIN_ARMS = 5

# Top-Two Thompson Sampling: probability of playing the leader vs the challenger.
# β=0.9 means 90% of draws go to the likely best arm.
TOP_TWO_BETA = 0.9

# Maximum number of contexts allowed for bandits.
MAX_NUMBER_OF_CONTEXTS = 10

# Maximum number of fields that may appear in any single list. Some types contain more than one list of fields, so
# there may be some multiple of this value in an object.
MAX_NUMBER_OF_FIELDS = 150

# Maximum number of filters we allow to define an audience.
MAX_NUMBER_OF_FILTERS = 20

# Maximum number of values in a single filter's value list.
MAX_NUMBER_OF_FILTER_VALUES = 200

# Maximum number of desired sample sizes a power check may request MDEs for in one call.
MAX_NUMBER_OF_POWER_CURVE_POINTS = 100

# Maximum length of GCP service account info JSON.
MAX_GCP_SERVICE_ACCOUNT_LEN = 8000

# Minimum notice for end date changes. Lets running jobs (snapshots, warehouse pulls) finish using the old end date
# and allows a full cycle on the new schedule, which runs every few hours. Also prevents accidentally ending an
# experiment immediately.
MIN_TIME_UNTIL_NEW_END_DATE = timedelta(hours=6)

# Turn.io related limits
TURN_REQUEST_TIMEOUT_SECONDS = 10

# Default number of hours between bandit updates if not specified.
DEFAULT_UPDATE_FREQUENCY_HOURS = 4
