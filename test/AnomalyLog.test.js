const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("AnomalyLog", function () {
  let anomalyLog;

  beforeEach(async function () {
    const AnomalyLog = await ethers.getContractFactory("AnomalyLog");
    anomalyLog = await AnomalyLog.deploy();
    await anomalyLog.waitForDeployment();
  });

  it("should start with zero anomalies", async function () {
    expect(await anomalyLog.getAnomalyCount()).to.equal(0);
  });

  it("should increment count after logging an anomaly", async function () {
    await anomalyLog.logAnomaly(
      "192.168.1.10", "10.0.0.1", "DDoS", 95, "Random Forest"
    );
    expect(await anomalyLog.getAnomalyCount()).to.equal(1);
  });

  it("should store and retrieve correct anomaly fields", async function () {
    await anomalyLog.logAnomaly(
      "10.0.0.5", "172.16.0.1", "Probe", 88, "Decision Tree"
    );
    const record = await anomalyLog.getAnomaly(0);
    expect(record.id).to.equal(0);
    expect(record.sourceIP).to.equal("10.0.0.5");
    expect(record.destIP).to.equal("172.16.0.1");
    expect(record.attackType).to.equal("Probe");
    expect(record.confidence).to.equal(88);
    expect(record.modelName).to.equal("Decision Tree");
    expect(record.timestamp).to.be.gt(0);
  });

  it("should emit AnomalyDetected event when logging", async function () {
    const tx = await anomalyLog.logAnomaly("1.2.3.4", "5.6.7.8", "R2L", 72, "Isolation Forest");
    const receipt = await tx.wait();

    // Find the AnomalyDetected event in the receipt
    const event = receipt.logs.find(log => {
      try { return anomalyLog.interface.parseLog(log).name === "AnomalyDetected"; }
      catch { return false; }
    });
    expect(event).to.not.be.undefined;

    // Verify event fields (except exact timestamp)
    const parsed = anomalyLog.interface.parseLog(event);
    expect(parsed.args.id).to.equal(0n);
    expect(parsed.args.attackType).to.equal("R2L");
    expect(parsed.args.confidence).to.equal(72n);
    expect(parsed.args.timestamp).to.be.gt(0n);
  });

  it("should return correct number of recent anomalies", async function () {
    for (let i = 0; i < 5; i++) {
      await anomalyLog.logAnomaly(
        `192.168.1.${i}`, "10.0.0.1", "DDoS", 90 + i, "Random Forest"
      );
    }
    const recent = await anomalyLog.getRecentAnomalies(3);
    expect(recent.length).to.equal(3);
    expect(recent[2].id).to.equal(4); // last one
  });

  it("should cap getRecentAnomalies at 50", async function () {
    for (let i = 0; i < 5; i++) {
      await anomalyLog.logAnomaly(
        `10.0.${i}.1`, "192.168.0.1", "Probe", 80, "Decision Tree"
      );
    }
    const recent = await anomalyLog.getRecentAnomalies(100);
    expect(recent.length).to.equal(5); // capped at actual total
  });

  it("should revert when accessing out-of-range id", async function () {
    await expect(anomalyLog.getAnomaly(999)).to.be.revertedWith(
      "AnomalyLog: id out of range"
    );
  });
});

// Helper
async function getBlockTimestamp() {
  const block = await ethers.provider.getBlock("latest");
  return block.timestamp;
}
