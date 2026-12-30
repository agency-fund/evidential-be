# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/agency-fund/evidential-be/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                                               |    Stmts |     Miss |   Cover |   Missing |
|----------------------------------------------------------------------------------- | -------: | -------: | ------: | --------: |
| src/xngin/apiserver/apikeys.py                                                     |       51 |        4 |     92% |     59-63 |
| src/xngin/apiserver/benchmarks/test\_draws\_perf.py                                |       91 |       62 |     32% |48, 52-93, 111-128, 143-159, 163, 171, 177-180, 192-215, 228-251, 264-278 |
| src/xngin/apiserver/certs/certs.py                                                 |       16 |        9 |     44% |19-23, 37-44 |
| src/xngin/apiserver/common\_field\_types.py                                        |       14 |        1 |     93% |        23 |
| src/xngin/apiserver/customlogging.py                                               |      105 |       14 |     87% |26-27, 145, 162-163, 170, 208-217, 225-226 |
| src/xngin/apiserver/database.py                                                    |       53 |        4 |     92% |40, 63, 69, 76 |
| src/xngin/apiserver/dependencies.py                                                |       12 |        1 |     92% |        12 |
| src/xngin/apiserver/dns/safe\_resolve.py                                           |       68 |       14 |     79% |47-58, 90, 113-114 |
| src/xngin/apiserver/dns/test\_safe\_resolve.py                                     |       45 |        2 |     96% |    49, 53 |
| src/xngin/apiserver/dwh/dwh\_errors.py                                             |      258 |       11 |     96% |158, 287, 309, 390-392, 400-402, 428, 434 |
| src/xngin/apiserver/dwh/dwh\_session.py                                            |      291 |       27 |     91% |86-88, 182-183, 252, 262, 305, 307, 317, 319, 342-343, 384, 397-406, 694-701, 705, 760, 777, 785 |
| src/xngin/apiserver/dwh/dwh\_test\_helpers.py                                      |      108 |       14 |     87% |183-192, 219-222, 226-227 |
| src/xngin/apiserver/dwh/dwh\_utils.py                                              |       37 |        3 |     92% |50, 57, 83 |
| src/xngin/apiserver/dwh/field\_aliases.py                                          |       27 |        1 |     96% |        42 |
| src/xngin/apiserver/dwh/google\_sheets.py                                          |      265 |        9 |     97% |51, 185, 263-265, 284-292, 295, 400 |
| src/xngin/apiserver/dwh/inspection\_types.py                                       |       55 |        6 |     89% |27, 45, 59, 68, 79, 85 |
| src/xngin/apiserver/dwh/inspections.py                                             |       19 |        1 |     95% |        33 |
| src/xngin/apiserver/dwh/participant\_metrics\_queries.py                           |      140 |        5 |     96% |87, 175, 269, 271, 298 |
| src/xngin/apiserver/dwh/queries.py                                                 |       47 |        2 |     96% |    92, 95 |
| src/xngin/apiserver/dwh/query\_constructors.py                                     |       83 |        4 |     95% |71-72, 91-92 |
| src/xngin/apiserver/dwh/test\_dialect\_sql.py                                      |       74 |        6 |     92% |494, 507, 510-513 |
| src/xngin/apiserver/dwh/test\_dwh\_errors\_bigquery.py                             |      228 |      170 |     25% |56, 61-63, 69-85, 91, 101-115, 120-126, 130-133, 137-141, 148-154, 159-170, 174-186, 192-226, 232-241, 245-257, 262-285, 291-293, 298-300, 305-312, 319-320, 325-341, 357-387 |
| src/xngin/apiserver/dwh/test\_dwh\_errors\_postgres.py                             |      230 |        3 |     99% |50, 315-316 |
| src/xngin/apiserver/dwh/test\_dwh\_identifiers\_bigquery.py                        |       76 |       44 |     42% |52-54, 61-62, 70-71, 85-118, 129-130, 134-135, 139-140, 146-147, 152-154, 170-174 |
| src/xngin/apiserver/dwh/test\_dwh\_identifiers\_redshift.py                        |       34 |       10 |     71% |44-45, 50-51, 57, 63, 67, 73, 78-79 |
| src/xngin/apiserver/dwh/test\_dwh\_records\_bigquery.py                            |       28 |       13 |     54% |24-25, 32-56 |
| src/xngin/apiserver/dwh/test\_dwh\_session.py                                      |      231 |        1 |     99% |       134 |
| src/xngin/apiserver/dwh/test\_dwh\_time\_types\_bigquery.py                        |       16 |        3 |     81% | 22-23, 30 |
| src/xngin/apiserver/dwh/test\_dwh\_time\_types\_redshift.py                        |       20 |        4 |     80% |29-30, 36, 42 |
| src/xngin/apiserver/dwh/test\_google\_sheets.py                                    |      834 |        6 |     99% |98, 133, 156-159 |
| src/xngin/apiserver/dwh/test\_queries.py                                           |       71 |        1 |     99% |       170 |
| src/xngin/apiserver/dwh/test\_query\_constructors.py                               |      154 |        2 |     99% |  436, 453 |
| src/xngin/apiserver/exceptionhandlers.py                                           |       74 |        4 |     95% |51, 67, 78, 92 |
| src/xngin/apiserver/exceptions\_common.py                                          |       51 |        2 |     96% |   127-128 |
| src/xngin/apiserver/flags.py                                                       |       67 |        4 |     94% |119, 122, 140, 143 |
| src/xngin/apiserver/openapi.py                                                     |       27 |        3 |     89% |113, 178, 180 |
| src/xngin/apiserver/pagination.py                                                  |      140 |       15 |     89% |101-102, 107-109, 115, 122, 155, 177, 298, 300, 311-314 |
| src/xngin/apiserver/request\_encapsulation\_middleware.py                          |       69 |        3 |     96% |   113-115 |
| src/xngin/apiserver/routers/admin/admin\_api.py                                    |      659 |       21 |     97% |272, 284, 295, 299, 513, 1268-1272, 1458, 1494, 1643, 1692-1698, 1713, 1720, 1748, 2031, 2074 |
| src/xngin/apiserver/routers/admin/admin\_api\_converters.py                        |       73 |        7 |     90% |102-103, 113, 141-142, 152-153 |
| src/xngin/apiserver/routers/admin/admin\_api\_types.py                             |      167 |        2 |     99% |    46, 48 |
| src/xngin/apiserver/routers/admin/generic\_handlers.py                             |       21 |        1 |     95% |        47 |
| src/xngin/apiserver/routers/admin/test\_admin\_api.py                              |     1953 |        3 |     99% |2984, 2997-2998 |
| src/xngin/apiserver/routers/admin/test\_admin\_extra.py                            |      112 |        5 |     96% |99, 130-131, 160-161 |
| src/xngin/apiserver/routers/admin/test\_admin\_users\_api.py                       |      411 |        1 |     99% |        36 |
| src/xngin/apiserver/routers/admin\_integrations/admin\_integrations\_api.py        |      152 |        2 |     99% |  174, 397 |
| src/xngin/apiserver/routers/admin\_integrations/admin\_integrations\_api\_types.py |       15 |        1 |     93% |        26 |
| src/xngin/apiserver/routers/auth/auth\_api.py                                      |      178 |        2 |     99% |   75, 212 |
| src/xngin/apiserver/routers/auth/discovery.py                                      |      221 |        7 |     97% |106, 150, 185, 211, 332, 335, 338 |
| src/xngin/apiserver/routers/auth/oidc\_settings.py                                 |       70 |        3 |     96% |   143-145 |
| src/xngin/apiserver/routers/auth/test\_auth\_api.py                                |      501 |        1 |     99% |       174 |
| src/xngin/apiserver/routers/auth/test\_auth\_dependencies.py                       |      354 |        6 |     98% |     60-66 |
| src/xngin/apiserver/routers/auth/test\_discovery.py                                |      233 |        1 |     99% |        90 |
| src/xngin/apiserver/routers/common\_api\_types.py                                  |      488 |       27 |     94% |239, 241, 594, 596, 598, 655, 979, 982, 1001, 1324, 1333, 1336-1337, 1347, 1349, 1359, 1361, 1379, 1713, 1720, 1910, 2101-2102, 2113, 2115, 2128-2129 |
| src/xngin/apiserver/routers/common\_enums.py                                       |      198 |       18 |     91% |67, 69, 95, 97, 99, 106, 161-162, 221, 276-279, 288, 327-328, 332, 364 |
| src/xngin/apiserver/routers/devidp.py                                              |      188 |        1 |     99% |       282 |
| src/xngin/apiserver/routers/experiments/experiments\_api.py                        |       99 |        1 |     99% |       352 |
| src/xngin/apiserver/routers/experiments/experiments\_common.py                     |      507 |       27 |     95% |284, 405-406, 429, 507, 518, 560-561, 572, 607, 612, 714, 806-807, 832, 989, 993, 1019-1020, 1042-1044, 1159, 1235-1236, 1273, 1419 |
| src/xngin/apiserver/routers/experiments/experiments\_common\_csv.py                |      118 |        6 |     95% |26, 32, 45, 142, 285-286 |
| src/xngin/apiserver/routers/experiments/experiments\_dependencies.py               |       46 |        3 |     93% |56, 77, 84 |
| src/xngin/apiserver/routers/experiments/property\_filters.py                       |       94 |        5 |     95% |94-95, 145, 157-158 |
| src/xngin/apiserver/routers/experiments/test\_experiments\_api.py                  |      706 |        7 |     99% |84, 195-196, 1294, 1299-1300, 1339 |
| src/xngin/apiserver/routers/experiments/test\_experiments\_common.py               |     1534 |        9 |     99% |287-288, 298, 1724-1726, 2313-2314, 2907 |
| src/xngin/apiserver/routers/experiments/test\_property\_filters.py                 |       58 |        1 |     98% |        25 |
| src/xngin/apiserver/routers/healthchecks\_api.py                                   |       41 |        1 |     98% |        75 |
| src/xngin/apiserver/routers/test\_assignment\_adapters.py                          |      235 |        1 |     99% |       103 |
| src/xngin/apiserver/routers/test\_healthchecks\_api.py                             |       32 |        2 |     94% |    37, 45 |
| src/xngin/apiserver/settings.py                                                    |      136 |       21 |     85% |66, 73, 125-126, 193, 198, 205-206, 258-261, 280, 302, 313, 315, 340, 349, 352, 366, 369 |
| src/xngin/apiserver/sql/queries.py                                                 |       33 |        4 |     88% | 21, 56-58 |
| src/xngin/apiserver/sqla/tables.py                                                 |      378 |        3 |     99% |69, 495, 499 |
| src/xngin/apiserver/storage/bootstrap.py                                           |      100 |        6 |     94% |95, 346, 349, 451-453 |
| src/xngin/apiserver/storage/bootstrap\_snapshots.py                                |      253 |       49 |     81% |134, 144-152, 169, 184, 186, 189-190, 196, 199, 201, 206, 211, 216, 306-308, 388, 396, 407, 504, 510, 522, 534, 580, 606-611, 627-654 |
| src/xngin/apiserver/storage/storage\_format\_converters.py                         |      211 |       11 |     95% |49, 150, 155-156, 273, 311, 329, 367, 503, 565-566 |
| src/xngin/apiserver/storage/test\_bootstrap\_bigquery.py                           |       22 |        6 |     73% |22-23, 34-39 |
| src/xngin/apiserver/test\_handler\_routes.py                                       |       49 |        4 |     92% |90, 93, 99, 103 |
| src/xngin/apiserver/test\_main.py                                                  |       23 |        1 |     96% |        27 |
| src/xngin/apiserver/test\_pagination.py                                            |      132 |        1 |     99% |       306 |
| src/xngin/apiserver/test\_request\_context\_middleware.py                          |      148 |        2 |     99% |    45, 49 |
| src/xngin/apiserver/testing/assertions.py                                          |       68 |        5 |     93% |20, 41, 58, 61, 69 |
| src/xngin/apiserver/testing/database\_plugin.py                                    |       33 |       11 |     67% |34-37, 39-42, 54-57 |
| src/xngin/apiserver/testing/helpers.py                                             |      101 |       21 |     79% |38, 57, 72, 74, 87, 97, 101, 103, 107, 147, 164-178 |
| src/xngin/apiserver/testing/stress\_dwh\_def.py                                    |       73 |        1 |     99% |       299 |
| src/xngin/apiserver/testing/stress\_loaders.py                                     |       53 |       16 |     70% |70-82, 88-109 |
| src/xngin/apiserver/testing/worker\_helpers.py                                     |      169 |       13 |     92% |127, 190, 238-240, 246, 249, 265, 271, 279-281, 297 |
| src/xngin/apiserver/worker/attempts.py                                             |      123 |        4 |     97% |242-243, 257-258 |
| src/xngin/apiserver/worker/jobs/bandit\_outcomes.py                                |       34 |        1 |     97% |        68 |
| src/xngin/apiserver/worker/jobs/base.py                                            |       39 |        1 |     97% |        62 |
| src/xngin/apiserver/worker/jobs/snapshot\_analysis.py                              |       58 |        2 |     97% |  102, 113 |
| src/xngin/apiserver/worker/jobs/test\_autofail.py                                  |       68 |        2 |     97% |     69-70 |
| src/xngin/apiserver/worker/jobs/test\_snapshot\_analysis.py                        |      214 |        9 |     96% |57-63, 426-427 |
| src/xngin/apiserver/worker/scheduler.py                                            |       81 |        2 |     98% |   103-104 |
| src/xngin/apiserver/worker/tq/handlers.py                                          |       85 |       11 |     87% |82-83, 129, 137-138, 149-158, 187-188 |
| src/xngin/apiserver/worker/tq/task\_queue\_thread.py                               |       30 |        1 |     97% |        57 |
| src/xngin/apiserver/worker/tq/test\_tq.py                                          |      242 |        2 |     99% |  103, 118 |
| src/xngin/apiserver/worker/tq/tq\_test\_support.py                                 |       48 |        5 |     90% |27-28, 46, 48, 70 |
| src/xngin/cli/commands/create\_testing\_dwh.py                                     |      259 |       71 |     73% |76, 112, 123, 178, 229, 250-260, 264-269, 286-287, 291-292, 296-331, 336-344, 349, 358-387, 537, 540-541, 571, 579, 585 |
| src/xngin/cli/commands/databases.py                                                |      103 |       60 |     42% |42-54, 59-63, 68-85, 94-117, 132-139, 144-154, 169-180 |
| src/xngin/cli/commands/test\_create\_testing\_dwh\_bigquery.py                     |       34 |       17 |     50% |31-40, 46-62 |
| src/xngin/cli/common.py                                                            |       42 |        4 |     90% |34-35, 64, 67 |
| src/xngin/cli/main.py                                                              |      188 |      130 |     31% |40-45, 51-59, 103-110, 125-138, 151-161, 165-168, 226-277, 301-312, 323-324, 332-333, 340-402, 425-463, 467 |
| src/xngin/db\_extensions/custom\_functions.py                                      |       29 |        2 |     93% |    35, 55 |
| src/xngin/events/common.py                                                         |       12 |        1 |     92% |        20 |
| src/xngin/events/experiment\_created.py                                            |       13 |        1 |     92% |        24 |
| src/xngin/ops/sentry.py                                                            |       20 |        1 |     95% |        79 |
| src/xngin/stats/assignment.py                                                      |      100 |        1 |     99% |       314 |
| src/xngin/stats/balance.py                                                         |       78 |        2 |     97% |  110, 212 |
| src/xngin/stats/bandit\_analysis.py                                                |       73 |        4 |     95% |134, 136, 199-200 |
| src/xngin/stats/bandit\_sampling.py                                                |      115 |       11 |     90% |235, 243, 278, 285, 313, 346, 348, 362, 368, 372, 401 |
| src/xngin/stats/bandit\_weights\_to\_prior.py                                      |       48 |        3 |     94% |30, 78, 122 |
| src/xngin/stats/cluster\_icc.py                                                    |       71 |        2 |     97% |    38, 62 |
| src/xngin/stats/cluster\_power.py                                                  |      146 |        5 |     97% |204, 226, 279, 282, 376 |
| src/xngin/stats/individual\_power.py                                               |      172 |       10 |     94% |67-69, 137, 140, 187-188, 253, 356, 474 |
| src/xngin/stats/power.py                                                           |       60 |        1 |     98% |       257 |
| src/xngin/stats/stats\_errors.py                                                   |       28 |        3 |     89% |10, 37, 45 |
| src/xngin/xsecrets/gcp\_kms\_provider.py                                           |       70 |       28 |     60% |64-79, 86-87, 104-108, 111, 115-123, 127-134 |
| src/xngin/xsecrets/provider.py                                                     |       19 |        1 |     95% |        46 |
| src/xngin/xsecrets/secretservice.py                                                |       64 |        7 |     89% |37, 45-46, 51-52, 104, 126 |
| src/xngin/xsecrets/test\_gcp\_kms\_provider.py                                     |      103 |       26 |     75% |40-42, 170-175, 182-189, 195-199, 206, 213-224 |
| src/xngin/xsecrets/test\_nacl\_provider.py                                         |       48 |        1 |     98% |        25 |
| **TOTAL**                                                                          | **26195** | **1267** | **95%** |           |

142 files skipped due to complete coverage.


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/agency-fund/evidential-be/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/agency-fund/evidential-be/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/agency-fund/evidential-be/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/agency-fund/evidential-be/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fagency-fund%2Fevidential-be%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/agency-fund/evidential-be/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.