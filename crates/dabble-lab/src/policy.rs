use dabble::train::{AdvantageEstimator, ClipRange, advantages_for_group, clipped_policy_loss};
use dabble_gym::addition::{ACTIONS, AdditionTask, TASKS};
use dabble_types::{LogProbability, Policy, PolicyVersion, Sample, Trajectory};
use rand::{
    SeedableRng,
    distr::{Distribution, weighted::WeightedIndex},
    rngs::StdRng,
};

use crate::LabError;

pub type AdditionTrajectory = Trajectory<AdditionTask, usize>;

/// A separate categorical distribution for every task. It can memorize tasks, not generalize.
pub struct TabularPolicy {
    logits: [[f64; ACTIONS]; TASKS],
    version: PolicyVersion,
    rng: StdRng,
}

impl TabularPolicy {
    pub fn new(seed: u64) -> Self {
        Self {
            logits: [[0.0; ACTIONS]; TASKS],
            version: PolicyVersion::default(),
            rng: StdRng::seed_from_u64(seed),
        }
    }

    pub fn version(&self) -> PolicyVersion {
        self.version
    }

    pub fn probabilities(&self, task: AdditionTask) -> [f64; ACTIONS] {
        let logits = self.logits[task.index()];
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut weights = logits.map(|logit| (logit - max).exp());
        let total: f64 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= total;
        }
        weights
    }

    pub fn expected_reward(&self) -> f64 {
        AdditionTask::all()
            .map(|task| self.probabilities(task)[task.answer()])
            .sum::<f64>()
            / TASKS as f64
    }

    /// One synchronous SGD update. Every batch is consumed once at its exact behavior version.
    /// Validation and gradient calculation finish before parameters/version are changed.
    pub fn update(
        &mut self,
        groups: &[Vec<AdditionTrajectory>],
        estimator: AdvantageEstimator,
        learning_rate: f64,
        clipping: ClipRange,
    ) -> Result<f64, LabError> {
        if groups.is_empty() || !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(LabError::InvalidConfiguration(
                "need a nonempty batch and positive finite learning rate",
            ));
        }
        let next_version = self.version.next()?;
        let mut gradient = [[0.0; ACTIONS]; TASKS];
        let mut mean_loss = 0.0;
        for group in groups {
            let advantages = advantages_for_group(group, self.version, estimator)?;
            for (trajectory, advantage) in group.iter().zip(advantages) {
                let normalizer =
                    groups.len() as f64 * group.len() as f64 * trajectory.decisions().len() as f64;
                for decision in trajectory.decisions() {
                    if decision.sample.action >= ACTIONS {
                        return Err(LabError::InvalidConfiguration(
                            "action is outside the categorical policy",
                        ));
                    }
                    let probabilities = self.probabilities(decision.observation);
                    let current = LogProbability::new(probabilities[decision.sample.action].ln())?;
                    let loss = clipped_policy_loss(
                        current,
                        decision.sample.behavior_log_probability,
                        advantage,
                        clipping,
                    )?;
                    let action_gradient = categorical_gradient(
                        &probabilities,
                        decision.sample.action,
                        loss.log_probability_gradient / normalizer,
                    );
                    for (target, value) in gradient[decision.observation.index()]
                        .iter_mut()
                        .zip(action_gradient)
                    {
                        *target += value;
                    }
                    mean_loss += loss.value / normalizer;
                }
            }
        }
        let mut updated = self.logits;
        for (parameters, gradients) in updated.iter_mut().zip(gradient) {
            for (parameter, gradient) in parameters.iter_mut().zip(gradients) {
                *parameter -= learning_rate * gradient;
                if !parameter.is_finite() {
                    return Err(LabError::NonFiniteUpdate);
                }
            }
        }
        self.logits = updated;
        self.version = next_version;
        Ok(mean_loss)
    }
}

impl Policy<AdditionTask, usize> for TabularPolicy {
    type Error = LabError;

    fn sample(&mut self, observation: &AdditionTask) -> Result<Sample<usize>, LabError> {
        let probabilities = self.probabilities(*observation);
        let action = WeightedIndex::new(probabilities)?.sample(&mut self.rng);
        Ok(Sample {
            action,
            behavior_log_probability: LogProbability::new(probabilities[action].ln())?,
            policy_version: self.version,
        })
    }
}

/// Chain rule for log-softmax. The finite experiments use this instead of an autodiff backend.
pub(crate) fn categorical_gradient<const N: usize>(
    probabilities: &[f64; N],
    action: usize,
    log_probability_gradient: f64,
) -> [f64; N] {
    std::array::from_fn(|index| {
        let indicator = if index == action { 1.0 } else { 0.0 };
        log_probability_gradient * (indicator - probabilities[index])
    })
}
