use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum ContractError {
    #[error("{field} must be finite")]
    NonFinite { field: &'static str },
    #[error("log probability must be nonpositive")]
    PositiveLogProbability,
    #[error("a trajectory must contain at least one policy decision")]
    EmptyTrajectory,
    #[error("policy version exhausted")]
    VersionExhausted,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reward(f64);

impl Reward {
    pub fn new(value: f64) -> Result<Self, ContractError> {
        if !value.is_finite() {
            return Err(ContractError::NonFinite { field: "reward" });
        }
        Ok(Self(value))
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

/// Log probability under the actual sampling distribution, including its temperature/support.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogProbability(f64);

impl LogProbability {
    pub fn new(value: f64) -> Result<Self, ContractError> {
        if !value.is_finite() {
            return Err(ContractError::NonFinite {
                field: "log probability",
            });
        }
        if value > 0.0 {
            return Err(ContractError::PositiveLogProbability);
        }
        Ok(Self(value))
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct PolicyVersion(pub u64);

impl PolicyVersion {
    pub fn next(self) -> Result<Self, ContractError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(ContractError::VersionExhausted)
    }
}
