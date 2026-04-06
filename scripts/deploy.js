const hre = require("hardhat");

async function main() {
  console.log("Deploying AnomalyLog contract...");

  const AnomalyLog = await hre.ethers.getContractFactory("AnomalyLog");
  const anomalyLog = await AnomalyLog.deploy();
  await anomalyLog.waitForDeployment();

  const address = await anomalyLog.getAddress();
  console.log("AnomalyLog deployed to:", address);

  // Write address to a file so Python can read it
  const fs = require("fs");
  fs.writeFileSync("deployed_address.txt", address);
  console.log("Address saved to deployed_address.txt");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
