use std::{io, num::NonZeroUsize};

use dabble_agent::{RolloutError, rollout};
use dabble_gym::{
    Environment, Transition,
    addition::{AdditionEnvironment, AdditionTask},
};
use dabble_types::{EpisodeEnd, LogProbability, Policy, PolicyVersion, Reward, Sample};

struct CorrectDigit;

impl Policy<AdditionTask, usize> for CorrectDigit {
    type Error = dabble_types::ContractError;
    fn sample(&mut self, observation: &AdditionTask) -> Result<Sample<usize>, Self::Error> {
        Ok(Sample {
            action: observation.answer(),
            behavior_log_probability: LogProbability::new(0.0)?,
            policy_version: PolicyVersion(0),
        })
    }
}

struct Counter {
    count: usize,
    finish_at: usize,
    fail: bool,
}

impl Environment for Counter {
    type Observation = AdditionTask;
    type Action = usize;
    type Error = io::Error;

    fn reset(&mut self) -> Result<Self::Observation, Self::Error> {
        self.count = 0;
        AdditionTask::new(1, 2).map_err(io::Error::other)
    }

    fn step(&mut self, _: &usize) -> Result<Transition<Self::Observation>, Self::Error> {
        self.count += 1;
        if self.fail {
            return Err(io::Error::other("tool execution failed"));
        }
        let reward = Reward::new(1.0).map_err(io::Error::other)?;
        if self.count == self.finish_at {
            Ok(Transition::Complete { reward })
        } else {
            Ok(Transition::Continue {
                observation: AdditionTask::new(1, 2).map_err(io::Error::other)?,
                reward,
            })
        }
    }
}

#[test]
fn terminal_last_step_and_budget_exhaustion_remain_distinct()
-> Result<(), Box<dyn std::error::Error>> {
    let limit = NonZeroUsize::try_from(2)?;
    let mut environment = Counter {
        count: 0,
        finish_at: 2,
        fail: false,
    };
    let complete = rollout(&mut environment, &mut CorrectDigit, limit)?;
    assert_eq!(complete.end(), EpisodeEnd::Completed);
    assert_eq!(complete.total_reward().value(), 2.0);
    environment.finish_at = 3;
    let truncated = rollout(&mut environment, &mut CorrectDigit, limit)?;
    assert_eq!(truncated.end(), EpisodeEnd::StepLimit);
    assert_eq!(environment.count, 2);
    assert_eq!(truncated.decisions().len(), 2);
    environment.fail = true;
    assert!(matches!(
        rollout(&mut environment, &mut CorrectDigit, limit),
        Err(RolloutError::Environment(_))
    ));
    assert_eq!(environment.count, 1);
    Ok(())
}

#[test]
fn arithmetic_verifier_owns_reward_and_episode_lifecycle() -> Result<(), Box<dyn std::error::Error>>
{
    let task = AdditionTask::new(8, 9)?;
    let mut environment = AdditionEnvironment::new(task);
    assert!(environment.step(&7).is_err());
    let trajectory = rollout(&mut environment, &mut CorrectDigit, NonZeroUsize::MIN)?;
    assert_eq!(trajectory.total_reward().value(), 1.0);
    assert_eq!(trajectory.end(), EpisodeEnd::Completed);
    assert!(environment.step(&7).is_err());
    environment.reset()?;
    assert!(environment.step(&10).is_err());
    assert!(
        matches!(environment.step(&6)?, Transition::Complete { reward } if reward.value() == 0.0)
    );
    Ok(())
}
