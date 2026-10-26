import * as Schema from 'effect/Schema';

const positiveInteger = Schema.Number.pipe(Schema.int(), Schema.positive());

const selectedIssueSchema = Schema.Struct({
  number: positiveInteger,
});

export const planSchema = Schema.standardSchemaV1(
  Schema.Struct({
    issues: Schema.Array(selectedIssueSchema),
  }),
);

export interface PlannedIssue {
  readonly number: number;
  readonly title: string;
  readonly branch: string;
}
