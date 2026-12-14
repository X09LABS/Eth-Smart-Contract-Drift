-- Creation block and timestamp for every X-SPIDE contract.
-- Run in Google BigQuery (public dataset bigquery-public-data.crypto_ethereum).
-- 1. Upload xspide_addresses.csv (one column: address, lower-case) as table
--    <your_project>.<your_dataset>.xspide_addresses
-- 2. Replace <your_project>.<your_dataset> below and run. Export the result as CSV.
--
-- Primary source: create-type traces (covers contracts deployed by EOAs and by
-- factory contracts). MIN() guards against the duplicate rows reported for the
-- contracts table (ethereum-etl issue #433), e.g. CREATE2 redeployments.
WITH addr AS (
  SELECT LOWER(address) AS address
  FROM `<your_project>.<your_dataset>.xspide_addresses`
),
from_traces AS (
  SELECT LOWER(t.to_address) AS address,
         MIN(t.block_number)    AS creation_block,
         MIN(t.block_timestamp) AS creation_time,
         COUNT(*)               AS n_create_traces
  FROM `bigquery-public-data.crypto_ethereum.traces` AS t
  JOIN addr ON LOWER(t.to_address) = addr.address
  WHERE t.trace_type = 'create' AND t.status = 1
  GROUP BY 1
),
from_contracts AS (   -- cross-check only
  SELECT LOWER(c.address) AS address,
         MIN(c.block_number)    AS contracts_block,
         MIN(c.block_timestamp) AS contracts_time,
         COUNT(*)               AS n_contract_rows
  FROM `bigquery-public-data.crypto_ethereum.contracts` AS c
  JOIN addr ON LOWER(c.address) = addr.address
  GROUP BY 1
)
SELECT addr.address,
       ft.creation_block, ft.creation_time, ft.n_create_traces,
       fc.contracts_block, fc.contracts_time, fc.n_contract_rows
FROM addr
LEFT JOIN from_traces    ft USING (address)
LEFT JOIN from_contracts fc USING (address)
ORDER BY ft.creation_block;
-- Checks after export: (a) rows with NULL creation_block; (b) rows where
-- n_create_traces > 1 or creation_block <> contracts_block (inspect by hand).
