// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title AnomalyLog
 * @notice Records IoT network anomalies detected by AI on-chain.
 *         Used for the ITBP 410 IoT Anomaly Detection demo — UAEU Spring 2026.
 */
contract AnomalyLog {

    // -----------------------------------------------------------------------
    // Data structures
    // -----------------------------------------------------------------------

    struct AnomalyRecord {
        uint256 id;
        uint256 timestamp;
        string  sourceIP;
        string  destIP;
        string  attackType;
        uint256 confidence;   // integer percentage, e.g. 97
        string  modelName;
    }

    // -----------------------------------------------------------------------
    // State
    // -----------------------------------------------------------------------

    AnomalyRecord[] private anomalies;

    // -----------------------------------------------------------------------
    // Events
    // -----------------------------------------------------------------------

    event AnomalyDetected(
        uint256 indexed id,
        string  attackType,
        uint256 confidence,
        uint256 timestamp
    );

    // -----------------------------------------------------------------------
    // Write functions
    // -----------------------------------------------------------------------

    /**
     * @notice Log a new anomaly on-chain.
     * @param sourceIP   Source IP address of the suspicious traffic
     * @param destIP     Destination IP address
     * @param attackType Predicted attack category (e.g. "DDoS", "Probe")
     * @param confidence Model confidence as integer percentage (0–100)
     * @param modelName  Name of the ML model that made the prediction
     * @return id        The ID assigned to this anomaly record
     */
    function logAnomaly(
        string calldata sourceIP,
        string calldata destIP,
        string calldata attackType,
        uint256 confidence,
        string calldata modelName
    ) external returns (uint256 id) {
        id = anomalies.length;
        anomalies.push(AnomalyRecord({
            id:         id,
            timestamp:  block.timestamp,
            sourceIP:   sourceIP,
            destIP:     destIP,
            attackType: attackType,
            confidence: confidence,
            modelName:  modelName
        }));
        emit AnomalyDetected(id, attackType, confidence, block.timestamp);
    }

    // -----------------------------------------------------------------------
    // Read functions
    // -----------------------------------------------------------------------

    /**
     * @notice Retrieve a single anomaly record by ID.
     */
    function getAnomaly(uint256 id) external view returns (AnomalyRecord memory) {
        require(id < anomalies.length, "AnomalyLog: id out of range");
        return anomalies[id];
    }

    /**
     * @notice Returns the total number of logged anomalies.
     */
    function getAnomalyCount() external view returns (uint256) {
        return anomalies.length;
    }

    /**
     * @notice Returns the last `count` records (up to 50).
     * @param count How many recent records to fetch
     */
    function getRecentAnomalies(uint256 count) external view returns (AnomalyRecord[] memory) {
        uint256 total = anomalies.length;
        if (count > 50) count = 50;
        if (count > total) count = total;

        AnomalyRecord[] memory result = new AnomalyRecord[](count);
        for (uint256 i = 0; i < count; i++) {
            result[i] = anomalies[total - count + i];
        }
        return result;
    }
}
